// Machines (A23-MACHINES-1): the "Machines" screen. One model that fits NO single computer runs over two or more computers of the private network,
// cut BETWEEN layers (pipeline split): the first computer holds the chat and the first layers, a helper holds the next layers, and only the hidden
// vector of each token crosses the network. It does NOT make the answer faster (generation goes through the computers one after the other); it makes a
// model FIT. This file is only the page: the plan, the link and the stages are done by the server (`/api/machines/*`, loopback owner only; the memory
// plan is `src/pipeplan.rs`). The pure logic (words, table rows, why Start is off, what to announce) is at the top and is exported for
// `tools/machines.test.js`; the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons and a real checkbox per device, a table with a caption and header cells, the state is always written in words (never only a
// colour), progress goes through announce() ONLY when the state or the health of a stage changes (never on every poll), each block is rebuilt only when
// its signature changes (the keyboard focus is not lost), no <section> inside the screen (the page CSS hides it), plain text only (never HTML strings).
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const WHY = ["invalid_input", "no_fit", "context", "link_too_slow", "too_slow"];
  const STATES = ["idle", "starting", "running", "stopping", "failed"];

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  const num = (x) => { const n = Number(x); if (!isFinite(n)) return 0; return n; };
  // one decimal under 100, none above; "0" for nothing
  function fmtNum(x) { const n = num(x); return n >= 100 ? String(Math.round(n)) : String(Math.round(n * 10) / 10); }
  // memory in words that need no translation: 820 MB, 6.4 GB
  function fmtMb(mb) { const n = num(mb); return n >= 1024 ? (n / 1024).toFixed(1) + " GB" : Math.round(n) + " MB"; }
  function baseName(p) { return String(p || "").split(/[\\/]/).pop(); }
  const isActiveState = (s) => !!s && (s.state === "starting" || s.state === "running" || s.state === "stopping");

  // the devices that can help: only those that gave a free RAM number are usable for a plan
  function usable(d) { return !!d && d.online !== false && d.ram_free_mb != null; }

  // the list sent to plan/start: the chosen devices in the order of the list, with the link numbers the page knows
  function helpersBody(devices, selected) {
    const out = [];
    for (const d of devices || []) {
      if (!selected.has(d.id)) continue;
      const e = { device_id: d.id };
      if (d.link && d.link.rtt_ms != null) e.rtt_ms = num(d.link.rtt_ms);
      if (d.link && d.link.mbit != null) e.mbit = num(d.link.mbit);
      out.push(e);
    }
    return out;
  }

  // why the Start button is off ("" = it can start); st = { model, devices, selected(Set), plan, refusal, running, planBusy }
  function whyNotStart(st) {
    if (st.running) return "mac_why_busy";
    if (!st.model) return "mac_why_model";
    if (!(st.devices || []).length) return "mac_why_devices";
    if (!st.selected || st.selected.size === 0) return "mac_why_pick";
    if (st.planBusy) return "mac_why_planning";
    if (st.refusal) return "mac_why_refused";
    if (!st.plan) return "mac_why_planning";
    return "";
  }

  // "layers 1 to 16" (the plan counts from 0 and the end is exclusive)
  function layersText(s, t) {
    const a = num(s.layer_start) + 1, b = num(s.layer_end);
    return sub(t(b > a ? "mac_layers" : b === a ? "mac_layer_one" : "mac_layers_none"), { a, b });
  }

  // the table of a plan: [{name, layers, memory, role, tight}]
  function planRows(plan, t) {
    return ((plan && plan.stages) || []).map((s) => {
      const roles = [];
      if (s.has_embedding) roles.push(t("mac_role_embed"));
      if (s.has_head) roles.push(t("mac_role_head"));
      return {
        name: s.name || "",
        layers: layersText(s, t),
        memory: sub(t("mac_mem_of"), { need: fmtMb(s.memory_mb), have: fmtMb(s.usable_mb) }),
        role: roles.length ? roles.join(", ") : "-",
        tight: num(s.usable_mb) > 0 && num(s.memory_mb) / num(s.usable_mb) > 0.9,
      };
    });
  }

  // the plan in words: an array of strings (one per line)
  function planWords(plan, model, t) {
    if (!plan) return [];
    const stages = plan.stages || [];
    const lines = [];
    lines.push(sub(t("mac_plan_intro"), { model: baseName(model) || "-", n: stages.length, ctx: plan.ctx || "" }));
    for (const s of stages) lines.push(sub(t("mac_plan_stage"), { name: s.name || "", layers: layersText(s, t), mem: fmtMb(s.memory_mb) }));
    lines.push(sub(t("mac_plan_gen"), { tps: fmtNum(plan.decode_tps) }));
    lines.push(plan.prefill_tps != null ? sub(t("mac_plan_prompt"), { tps: fmtNum(plan.prefill_tps) }) : plan.prefill_link_tps != null ? sub(t("mac_plan_prompt_link"), { tps: fmtNum(plan.prefill_link_tps) }) : t("mac_plan_prompt_none"));
    if (num(plan.decode_tps) < 2) lines.push(t("mac_plan_slow"));
    if ((plan.left_out || []).length) lines.push(sub(t("mac_plan_leftout"), { names: plan.left_out.join(", ") }));
    return lines;
  }

  // the card of a refusal: {title, text, hint}; the text is the server's own sentence (English; a message that matches SERVER_MSGS is translated by tm())
  function refusalView(r, t, tmf) {
    const why = WHY.includes(r && r.why) ? r.why : "invalid_input";
    const v = { title: t("mac_ref_" + why), text: tmf ? tmf((r && r.message) || "") : (r && r.message) || "", hint: "" };
    if (r && r.max_ctx != null) v.hint = sub(t("mac_ref_maxctx"), { n: r.max_ctx });
    return v;
  }

  // the link verdict of a device from what the server knows: {level, text}; level is good / usable / poor / none
  function linkView(d, t) {
    const l = d && d.link;
    if (!l) return { level: "none", text: t("mac_link_none") };
    const level = ["good", "usable", "poor"].includes(l.level) ? l.level : "poor";
    return { level, text: sub(t("mac_link_" + level), { rtt: fmtNum(l.rtt_ms), mbit: l.mbit != null ? fmtNum(l.mbit) : "?" }) };
  }

  function ramText(d, t) { return d && d.ram_free_mb != null ? sub(t("mac_ram_free"), { free: fmtMb(d.ram_free_mb) }) : t("mac_ram_unknown"); }

  // the status line while it runs
  function statusView(s, t, tmf) {
    if (!s || !STATES.includes(s.state) || s.state === "idle") return { state: "idle", headline: t("mac_st_idle"), lines: [], error: "" };
    const stages = s.stages || [];
    const lines = stages.map((g) => sub(t(g.healthy === false ? "mac_stage_bad" : "mac_stage_ok"), { name: g.name || "", layers: layersText(g, t), rtt: g.rtt_ms != null ? fmtNum(g.rtt_ms) : "-" }));
    let headline = t("mac_st_" + s.state);
    if (s.state === "running") headline = sub(t("mac_st_running"), { n: stages.length, rtt: s.rtt_ms != null ? fmtNum(s.rtt_ms) : "-", tps: s.est_tps != null ? fmtNum(s.est_tps) : "-" });
    return { state: s.state, headline, lines, error: s.error ? (tmf ? tmf(s.error) : s.error) : "" };
  }

  // what to announce when the status moves from `prev` to `next` ("" = nothing; never on a plain poll with no change)
  function announceFor(prev, next, t, tmf) {
    const p = prev && STATES.includes(prev.state) ? prev.state : "idle", n = next && STATES.includes(next.state) ? next.state : "idle";
    if (p !== n) {
      if (n === "failed") return t("mac_st_failed") + (next.error ? " " + (tmf ? tmf(next.error) : next.error) : "");
      if (n === "running") return t("mac_ann_running");
      if (n === "idle") return t("mac_ann_stopped");
      return t("mac_st_" + n);
    }
    // same state: only a stage that stopped answering (or came back) is worth a word
    const bad = (s) => ((s && s.stages) || []).filter((g) => g.healthy === false).map((g) => g.name).join(",");
    if (n === "running" && bad(prev) !== bad(next)) {
      const b = bad(next);
      return b ? sub(t("mac_ann_stage_bad"), { names: b.split(",").join(", ") }) : t("mac_ann_stage_back");
    }
    return "";
  }

  // a short string that changes only when the screen of that block must be rebuilt
  function viewSig(v) { return JSON.stringify(v); }

  // ---- the server's shapes (src/machines_api.rs) -> the shapes this page draws. Both the old assumed shapes and the real ones are accepted.
  const WHY_MAP = { NoFit: "no_fit", Context: "context", LinkTooSlow: "link_too_slow", TooSlow: "too_slow", InvalidInput: "invalid_input" };
  function normRefusal(r) { return r && typeof r === "object" ? Object.assign({}, r, { why: WHY_MAP[r.why] || r.why }) : r; }
  // the link chip of a helper from its round trip alone (the thresholds of the link test: up to 5 ms good, up to 30 ms usable); the speed is not measured here
  function linkOfHelper(h) {
    if (h.link) return h.link;
    if (h.rtt_ms == null) return null;
    const r = num(h.rtt_ms);
    return { level: r <= 5 ? "good" : r <= 30 ? "usable" : "poor", rtt_ms: r, mbit: h.mbit != null ? h.mbit : null };
  }
  // GET /machines/devices: { this, network_on, helpers: [...], clients } (real) or { enabled, devices, model, ctx, port } (assumed before the server existed)
  function normDevices(j) {
    j = j || {};
    if (!Array.isArray(j.helpers)) return { real: false, enabled: j.enabled !== false, devices: Array.isArray(j.devices) ? j.devices : [], model: j.model || "", ctx: Number(j.ctx) || 0, port: j.port || 0 };
    const devices = j.helpers.map((h) => ({ id: String(h.device_id), label: h.name || "", ip: h.host || "", helperPort: h.port, online: h.online !== false, ram_free_mb: h.ram_free_mb != null ? h.ram_free_mb : null, ram_total_mb: h.ram_total_mb != null ? h.ram_total_mb : null, link: linkOfHelper(h), busy: !!h.busy, forgettable: true }));
    return { real: true, enabled: true, devices, model: j.model || "", ctx: Number(j.ctx) || 0, port: j.port || 0 };
  }
  // the plan of the server: the devices left out come as ids, the page names them
  function normPlan(p, devices) {
    if (!p || typeof p !== "object") return p;
    const names = new Map((devices || []).map((d) => [d.id, d.label]));
    return Object.assign({}, p, { left_out: (p.left_out || []).map((x) => names.get(String(x)) || String(x)) });
  }
  // GET /machines/status: { state: stopped|starting|ready|error, message, plan, stage_health, tps_estimate } (real) -> { state: idle|starting|running|failed, error, stages, rtt_ms, est_tps }
  function normStatus(j) {
    if (!j || typeof j !== "object") return j;
    if (j.status && typeof j.status === "object") return normStatus(j.status);
    if (!Array.isArray(j.stage_health) && !["stopped", "ready", "error"].includes(j.state)) return j;
    const state = { stopped: "idle", ready: "running", error: "failed" }[j.state] || j.state;
    const planStages = (j.plan && j.plan.stages) || [];
    const stages = (j.stage_health || []).map((g) => {
      const ps = planStages.find((x) => String(x.device_id) === String(g.device)) || {};
      return { name: g.name || "", healthy: g.ok !== false, rtt_ms: g.rtt_ms != null ? g.rtt_ms : null, layer_start: num(ps.layer_start), layer_end: num(ps.layer_end), error: g.error };
    });
    const rtts = stages.map((g) => g.rtt_ms).filter((x) => x != null);
    return { state, error: j.message || "", stages, rtt_ms: rtts.length ? Math.max(...rtts) : null, est_tps: j.tps_estimate != null ? j.tps_estimate : null };
  }
  // "192.168.1.20" or "192.168.1.20:8421" -> { host, port }; null when it is not an IPv4 address with a valid port
  function parseHost(text, defaultPort) {
    const m = String(text == null ? "" : text).trim().replace(/^https?:\/\//i, "").replace(/\/+$/, "").match(/^([0-9.]+)(?::([0-9]{1,5}))?$/);
    if (!m) return null;
    const parts = m[1].split(".");
    if (parts.length !== 4 || !parts.every((p) => /^[0-9]{1,3}$/.test(p) && Number(p) <= 255)) return null;
    const port = m[2] !== undefined ? Number(m[2]) : Number(defaultPort) || 8421;
    return port >= 1 && port <= 65535 ? { host: parts.map((p) => String(Number(p))).join("."), port } : null;
  }

  const Logic = { WHY, STATES, sub, fmtNum, fmtMb, baseName, usable, helpersBody, whyNotStart, layersText, planRows, planWords, refusalView, linkView, ramText, statusView, announceFor, viewSig, isActiveState, normRefusal, normDevices, normPlan, normStatus, parseHost, linkOfHelper };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const PLAN_DELAY_MS = 350, STATUS_MS = 2000, DEVICES_MS = 6000;
  const S = {
    loaded: false, enabled: true, real: false, pair: { addr: "", pin: "", name: "", busy: false, err: "", ok: "" }, devices: [], model: "", ctx: 0, selected: new Set(),
    plan: null, refusal: null, planErr: "", planBusy: false, planSeq: 0,
    status: null, statusErr: "", actErr: "", busy: false, sigs: {}, timers: { plan: 0, status: 0, devices: 0 },
  };
  let root = null, boxes = {};

  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const isSession = (e) => !!e && e.name === "SessionError";
  const tmf = (m) => (typeof tm === "function" ? tm(m) : String(m));
  const running = () => isActiveState(S.status);
  const isOpen = () => { const s = document.getElementById("s-mac"); return !s || !s.classList || s.classList.contains("on"); };

  function injectCss() {
    if (document.getElementById("mac-css")) return;
    document.head.append(h("style", { id: "mac-css" }, `
      #mac-screen .mac-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:12px; }
      #mac-screen .mac-card h3 { margin:0 0 6px; }
      #mac-screen .mac-card.warn { background:var(--warn); border-color:var(--warn-line); }
      #mac-screen ul.mac-list { list-style:none; margin:6px 0 0; padding:0; }
      #mac-screen li.mac-dev { display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; padding:8px 0; border-top:1px solid var(--line); }
      #mac-screen li.mac-dev:first-child { border-top:0; }
      #mac-screen .mac-dev-n { flex:1 1 14em; min-width:0; overflow-wrap:anywhere; }
      #mac-screen .mac-link { font-weight:600; }
      #mac-screen table.mac-table { border-collapse:collapse; width:100%; margin-top:8px; }
      #mac-screen table.mac-table caption { text-align:start; font-weight:600; padding-bottom:4px; }
      #mac-screen table.mac-table th, #mac-screen table.mac-table td { text-align:start; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
      #mac-screen .mac-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
      #mac-screen .mac-err { color:var(--err); overflow-wrap:anywhere; }
      #mac-screen .mac-state { font-weight:600; }
      #mac-screen .mac-plan p { margin:4px 0; }
      #mac-screen .mac-tblwrap { overflow-x:auto; }
      @media (max-width:600px) { #mac-screen .mac-row .btn { flex:1 1 100%; } #mac-screen li.mac-dev { flex-direction:column; align-items:flex-start; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- blocks
  function setBlock(name, sig, build) {
    if (S.sigs[name] === sig) return;
    S.sigs[name] = sig;
    const kids = build();
    boxes[name].replaceChildren(...kids);
  }

  function openNetwork() { const b = document.getElementById("lan-btn"); if (b) b.click(); }

  function paintIntro() {
    setBlock("intro", "intro", () => [
      h("div", { class: "mac-card", role: "group", "aria-labelledby": "mac-intro-h" },
        h("h3", { id: "mac-intro-h" }, T("mac_title")),
        h("p", {}, T("mac_honest_fit")),
        h("ul", {}, h("li", {}, T("mac_honest_nospeed")), h("li", {}, T("mac_honest_both")), h("li", {}, T("mac_honest_leave")))),
    ]);
  }

  function devicesView() {
    return { enabled: S.enabled, devices: S.devices, selected: [...S.selected], err: S.statusErr, locked: running() };
  }
  function paintDevices(force) {
    if (force) S.sigs.devices = null;
    setBlock("devices", viewSig(devicesView()), () => {
      const kids = [h("h3", { id: "mac-dev-h" }, T("mac_dev_h"))];
      if (S.statusErr) kids.push(h("p", { class: "mac-err", id: "mac-dev-err" }, S.statusErr));
      if (!S.devices.length) {
        kids.push(h("p", { class: "hint", id: "mac-empty" }, T(S.enabled ? "mac_dev_none" : "mac_dev_off")));
        if (!S.real) {
          const b = h("button", { type: "button", class: "btn sec", id: "mac-open-net" }, T("mac_open_net"));
          b.onclick = openNetwork;
          kids.push(h("div", { class: "mac-row" }, b));
        }
      } else {
        const ul = h("ul", { class: "mac-list", "aria-labelledby": "mac-dev-h" });
        const lt = typeof window !== "undefined" ? window.BuritiLinkTest : null;
        const ltx = { port: S.port || 8421, refresh: () => { paintDevices(true); loadDevices(); } };
        for (const d of S.devices) {
          const name = d.label || T("lan_dev_unknown");
          const cb = h("input", { type: "checkbox", id: "mac-use-" + d.id });
          cb.checked = S.selected.has(d.id);
          cb.disabled = running() || !usable(d);
          cb.onchange = () => { if (cb.checked) S.selected.add(d.id); else S.selected.delete(d.id); paintDevices(true); schedulePlan(); };
          const lv = linkView(d, t);
          ul.append(h("li", { class: "mac-dev", id: "mac-dev-" + d.id },
            h("span", { class: "mac-dev-n" }, h("strong", {}, name), " ", h("code", { style: "direction:ltr;unicode-bidi:isolate" }, d.ip || "")),
            h("label", {}, cb, " ", T("mac_use_help")),
            h("span", { class: "hint", id: "mac-ram-" + d.id }, Logic.ramText(d, t)),
            h("span", { class: "mac-link", id: "mac-link-" + d.id }, T("mac_link_h") + " ", lv.text),
            d.forgettable ? forgetButton(d, name) : null,
            lt && lt.toggleButton ? lt.toggleButton(d, name, ltx) : null,
            lt && lt.panel ? lt.panel(d, ltx) : null));
        }
        kids.push(ul);
        if (S.devices.some((d) => !usable(d))) kids.push(h("p", { class: "hint" }, T("mac_dev_unusable")));
      }
      return kids;
    });
  }

  function forgetButton(d, name) {
    const b = h("button", { type: "button", class: "btn sec sm", id: "mac-forget-" + d.id }, T("mac_forget", { name }));
    b.disabled = running();
    b.onclick = async () => {
      try {
        await post("/machines/forget", { device_id: d.id });
        S.selected.delete(d.id);
        announce(T("mac_forgot", { name }));
        await loadDevices();
        schedulePlan();
      } catch (e) { if (!isSession(e)) { S.statusErr = errText(e); announce(S.statusErr); paintDevices(true); } }
    };
    return b;
  }

  // connect to a helper: its address and the PIN it shows (POST /machines/pair; the helper keeps nothing but the pairing)
  function paintPair() {
    const P = S.pair;
    setBlock("pair", viewSig({ real: S.real, busy: P.busy, err: P.err, ok: P.ok, locked: running() }), () => {
      if (!S.real) return [];
      const inp = (id, key, extra) => { const e = h("input", Object.assign({ id, type: "text", autocomplete: "off", spellcheck: "false", style: "direction:ltr" }, extra || {})); e.value = P[key]; e.oninput = () => { P[key] = e.value; }; return e; };
      const addr = inp("mac-pair-addr", "addr", { inputmode: "decimal", style: "width:15em;direction:ltr" });
      const pin = inp("mac-pair-pin", "pin", { inputmode: "numeric", maxlength: "6", pattern: "[0-9]*", style: "width:7em;letter-spacing:.2em;direction:ltr" });
      const name = inp("mac-pair-name", "name", { style: "width:12em" });
      const go = h("button", { type: "button", class: "btn", id: "mac-pair-go" }, P.busy ? T("mac_pair_busy") : T("mac_pair_go"));
      go.disabled = P.busy || running();
      go.onclick = onPair;
      pin.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); go.click(); } };
      const kids = [h("h3", { id: "mac-pair-h" }, T("mac_pair_h")), h("p", { class: "hint" }, T("mac_pair_hint")),
        h("div", { class: "mac-row", role: "group", "aria-labelledby": "mac-pair-h" }, h("label", {}, T("mac_pair_addr"), " ", addr), h("label", {}, T("mac_pair_pin"), " ", pin), h("label", {}, T("mac_pair_name"), " ", name), go)];
      if (P.err) kids.push(h("p", { class: "mac-err", id: "mac-pair-err", role: "alert" }, P.err));
      if (P.ok) kids.push(h("p", { class: "hint", id: "mac-pair-ok" }, P.ok));
      return kids;
    });
  }
  async function onPair() {
    const P = S.pair;
    P.err = ""; P.ok = "";
    const a = parseHost(P.addr, 8421);
    if (!a) { P.err = T("err_linktest_addr"); paintPair(); announce(P.err); return; }
    P.busy = true; paintPair(); announce(T("mac_pair_busy"));
    try {
      const body = { host: a.host, port: a.port, pin: P.pin.trim() };
      if (P.name.trim()) body.name = P.name.trim();
      const j = await (await post("/machines/pair", body)).json();
      P.ok = T("mac_pair_done", { name: (j && j.name) || a.host }); P.pin = ""; P.addr = ""; P.name = "";
      announce(P.ok);
      await loadDevices();
    } catch (e) { if (!isSession(e)) { P.err = errText(e); announce(P.err); } }
    P.busy = false; paintPair();
  }

  function modelView() { return { model: S.model, ctx: S.ctx }; }
  function paintModel() {
    setBlock("model", viewSig(modelView()), () => [
      h("div", { class: "mac-card", role: "group", "aria-labelledby": "mac-model-h" },
        h("h3", { id: "mac-model-h" }, T("mac_model_h")),
        S.model ? h("p", {}, h("code", { id: "mac-model", style: "direction:ltr;unicode-bidi:isolate" }, baseName(S.model)), " ", S.ctx ? T("mac_ctx", { n: S.ctx }) : "") : h("p", { class: "hint", id: "mac-model-none" }, T("mac_model_none")),
        h("p", { class: "hint" }, T("mac_model_same"))),
    ]);
  }

  function paintPlan() {
    const view = { plan: S.plan, refusal: S.refusal, err: S.planErr, busy: S.planBusy, pick: S.selected.size, model: S.model };
    setBlock("plan", viewSig(view), () => {
      const card = h("div", { class: "mac-card mac-plan" + (S.refusal || S.planErr ? " warn" : ""), role: "group", "aria-labelledby": "mac-plan-h", id: "mac-plan" }, h("h3", { id: "mac-plan-h" }, T("mac_plan_h")));
      if (S.selected.size === 0) { card.append(h("p", { class: "hint", id: "mac-plan-pick" }, T("mac_plan_pick"))); return [card]; }
      if (S.planBusy && !S.plan && !S.refusal) { card.append(h("p", { class: "hint", id: "mac-plan-busy" }, T("mac_plan_busy"))); return [card]; }
      if (S.planErr) { card.append(h("p", { class: "mac-err", id: "mac-plan-err" }, S.planErr)); return [card]; }
      if (S.refusal) {
        const r = refusalView(S.refusal, t, tmf);
        card.append(h("p", { class: "mac-state", id: "mac-ref-title" }, r.title), h("p", { id: "mac-ref-text" }, r.text));
        if (r.hint) card.append(h("p", { class: "hint", id: "mac-ref-hint" }, r.hint));
        return [card];
      }
      if (!S.plan) return [card];
      for (const line of planWords(S.plan, S.model, t)) card.append(h("p", {}, line));
      const rows = planRows(S.plan, t);
      const tbl = h("table", { class: "mac-table", id: "mac-table" },
        h("caption", {}, T("mac_table_cap")),
        h("thead", {}, h("tr", {}, ...["mac_col_machine", "mac_col_layers", "mac_col_mem", "mac_col_role"].map((k) => h("th", { scope: "col" }, T(k))))),
        h("tbody", {}, ...rows.map((r) => h("tr", {}, h("th", { scope: "row" }, r.name), h("td", {}, r.layers), h("td", {}, r.memory + (r.tight ? " " + T("mac_tight") : "")), h("td", {}, r.role)))));
      card.append(h("div", { class: "mac-tblwrap" }, tbl));
      return [card];
    });
  }

  function whyKey() {
    return whyNotStart({ model: S.model, devices: S.devices, selected: S.selected, plan: S.plan, refusal: S.refusal || (S.planErr ? {} : null), running: running(), planBusy: S.planBusy });
  }
  function paintActions() {
    const why = whyKey();
    const view = { why, busy: S.busy, run: running(), err: S.actErr };
    setBlock("actions", viewSig(view), () => {
      const start = h("button", { type: "button", class: "btn", id: "mac-start", "aria-describedby": "mac-why" }, T("mac_start"));
      const stop = h("button", { type: "button", class: "btn sec", id: "mac-stop" }, T("mac_stop"));
      start.disabled = !!why || S.busy; stop.disabled = !running() || S.busy;
      start.onclick = onStart; stop.onclick = onStop;
      const kids = [h("div", { class: "mac-row" }, start, stop), h("p", { class: "hint", id: "mac-why" }, why ? T(why) : "")];
      if (S.actErr) kids.push(h("p", { class: "mac-err", id: "mac-act-err", role: "alert" }, S.actErr));
      return kids;
    });
  }

  function paintStatus() {
    const v = statusView(S.status, t, tmf);
    setBlock("status", viewSig(v), () => {
      const card = h("div", { class: "mac-card" + (v.state === "failed" ? " warn" : ""), role: "group", "aria-labelledby": "mac-st-h", id: "mac-status" }, h("h3", { id: "mac-st-h" }, T("mac_st_h")), h("p", { class: "mac-state", id: "mac-st-line" }, v.headline));
      if (v.lines.length) card.append(h("ul", { class: "mac-list", id: "mac-st-stages" }, ...v.lines.map((l) => h("li", {}, l))));
      if (v.error) card.append(h("p", { class: "mac-err", id: "mac-st-err" }, v.error));
      return [card];
    });
  }

  function paintAll() { paintIntro(); paintDevices(); paintPair(); paintModel(); paintPlan(); paintActions(); paintStatus(); }

  function build() {
    injectCss();
    S.sigs = {};
    boxes = {};
    const order = ["intro", "devices", "pair", "model", "plan", "actions", "status"];
    const kids = order.map((n) => { boxes[n] = h("div", { id: "mac-b-" + n }); if (n === "devices") boxes[n].className = "mac-card"; return boxes[n]; });
    root.replaceChildren(...kids);
    paintAll();
  }

  // ---------------------------------------------------------------------------------------- server calls
  async function loadDevices() {
    try {
      const j = normDevices(await (await api("/machines/devices")).json());
      S.real = j.real;
      S.enabled = j.enabled;
      S.devices = j.devices;
      // the real server names the catalog id of the current model (a path would be refused by the plan); the old shape falls back to the settings
      if (j.model) S.model = j.model; else if (j.real) S.model = ""; else if (!S.model && typeof SETTINGS !== "undefined" && SETTINGS) S.model = SETTINGS.model_path || SETTINGS.model || "";
      S.ctx = j.ctx || (typeof SETTINGS !== "undefined" && SETTINGS && Number(SETTINGS.ctx_size)) || S.ctx || 0;
      if (j.port) S.port = j.port;
      // a device that left the list cannot stay chosen
      const ids = new Set(S.devices.map((d) => d.id));
      let changed = false;
      for (const id of [...S.selected]) if (!ids.has(id)) { S.selected.delete(id); changed = true; }
      S.loaded = true;
      paintDevices(); paintPair(); paintModel(); paintActions();
      if (changed) schedulePlan();
    } catch (e) { if (!isSession(e)) { S.devices = S.devices || []; S.statusErr = errText(e); paintDevices(); } }
  }

  function schedulePlan() {
    clearTimeout(S.timers.plan);
    S.plan = null; S.refusal = null; S.planErr = "";
    if (S.selected.size === 0 || !S.model) { S.planBusy = false; S.planSeq++; paintPlan(); paintActions(); return; }
    S.planBusy = true; paintPlan(); paintActions();
    S.timers.plan = setTimeout(doPlan, PLAN_DELAY_MS);
  }
  async function doPlan() {
    const seq = ++S.planSeq;
    try {
      const j = await (await post("/machines/plan", { model: S.model, ctx: S.ctx || 2048, helpers: helpersBody(S.devices, S.selected) })).json();
      if (seq !== S.planSeq) return;
      const ref = normRefusal(j.refusal || j.refuse || (j.ok === false ? j : null));
      if (ref) { S.refusal = ref; S.plan = null; announce(refusalView(ref, t, tmf).title + ". " + refusalView(ref, t, tmf).text); }
      else { S.plan = normPlan(j.plan, S.devices) || null; S.refusal = null; }
      S.planErr = "";
    } catch (e) { if (seq !== S.planSeq) return; if (isSession(e)) return; S.planErr = errText(e); S.plan = null; S.refusal = null; announce(S.planErr); }
    S.planBusy = false;
    paintPlan(); paintActions();
  }

  async function onStart() {
    if (whyKey() || S.busy) return;
    S.busy = true; S.actErr = ""; paintActions(); announce(T("mac_st_starting"));
    try {
      const j = await (await post("/machines/start", { model: S.model, ctx: S.ctx || 2048, helpers: helpersBody(S.devices, S.selected) })).json();
      if (j && j.ok === false && j.refusal) { S.refusal = normRefusal(j.refusal); S.plan = null; announce(refusalView(S.refusal, t, tmf).title); paintPlan(); }
      else applyStatus(normStatus(j));
    } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.busy = false; paintDevices(true); paintActions(); paintStatus(); pollStatus();
  }
  async function onStop() {
    if (S.busy) return;
    S.busy = true; S.actErr = ""; paintActions(); announce(T("mac_st_stopping"));
    try {
      const j = await (await post("/machines/stop", {})).json();
      applyStatus(j && j.ok === true && j.state === undefined ? { state: "idle", stages: [] } : normStatus(j));
    } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.busy = false; paintDevices(true); paintActions(); paintStatus();
  }

  function applyStatus(next) {
    const prev = S.status;
    S.status = next && typeof next === "object" ? next : null;
    const a = announceFor(prev, S.status, t, tmf);
    if (a) announce(a);
    paintDevices(); paintActions(); paintStatus();
  }
  async function fetchStatus() {
    try { applyStatus(normStatus(await (await api("/machines/status")).json())); S.statusErr = ""; } catch (e) { if (!isSession(e)) S.statusErr = errText(e); }
  }
  function pollStatus() {
    clearTimeout(S.timers.status);
    if (!running()) return;
    S.timers.status = setTimeout(async () => { await fetchStatus(); pollStatus(); }, STATUS_MS);
  }
  function pollDevices() {
    clearTimeout(S.timers.devices);
    S.timers.devices = setTimeout(async () => { if (isOpen() && !S.busy) await loadDevices(); pollDevices(); }, DEVICES_MS);
  }

  // ---------------------------------------------------------------------------------------- start
  async function activate() {
    if (!root) return;
    if (!boxes.intro) build();
    await loadDevices();
    await fetchStatus();
    pollStatus(); pollDevices();
  }

  function init() {
    root = document.getElementById("mac-screen");
    const tabBtn = document.getElementById("t-mac");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: everything is painted again from the state
  window.macRelang = function () { if (root && boxes.intro) build(); };
  window.BuritiMachines = { _state: S };
  init();
})();
