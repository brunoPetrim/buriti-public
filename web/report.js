// "Report this problem" (D143). Loaded before the main script so that early errors are seen; everything that needs the page
// (announce, t, api, the DOM) is looked up when it is used.
// Privacy: the last 20 events stay in MEMORY only; no request or answer body is kept (only the status, the method, the path without
// its query and the error code/message of the server). The text of the report is built and cleaned by the SERVER
// (POST /api/report/prepare and /link, tested in Rust). Nothing leaves the computer except the address the user clicks.
(() => {
  "use strict";
  const MAX = 20;
  const EV = [];
  const seen = new Set(); // keys of errors whose bar was shown or dismissed: one bar per kind of error
  let trigger = null, crash = null, unloading = false, bar = null, dlg = null, lastLink = null, timer = 0;
  window.addEventListener("pagehide", () => { unloading = true; });

  const cut = (s, n) => { s = s == null ? "" : String(s); return s.length > n ? s.slice(0, n) : s; };
  const tt = (k) => (typeof t === "function" ? t(k) : k);

  // a coded server error ({"code":"err_x","args":[],"en":"..."}) or plain text
  function parseServer(text) {
    const s = cut(text, 2000).trim();
    if (s.charAt(0) === "{") {
      try {
        const o = JSON.parse(s);
        if (o && typeof o.code === "string") return { code: cut(o.code, 60), msg: cut(o.en, 300) };
        if (o && o.error) return { code: "", msg: cut(typeof o.error === "string" ? o.error : o.error.message, 300) };
      } catch (e) { /* plain text */ }
    }
    return { code: "", msg: cut(s, 300) };
  }
  function lastApiPath(p) { return cut(String(p || "").split("?")[0].split("#")[0], 100); }

  function record(ev, show) {
    ev.t = Date.now();
    EV.push(ev);
    while (EV.length > MAX) EV.shift();
    if (show) { trigger = ev; showBar(ev); }
  }
  const keyOf = (ev) => [ev.kind, ev.code, ev.status, ev.path, ev.code ? "" : cut(ev.msg, 40)].join("|");

  // ---- capture in the page
  window.addEventListener("error", (e) => {
    if (e.target && e.target !== window) return; // a failed image or script tag is not a program error
    const m = String(e.message || "");
    if (/ResizeObserver loop/.test(m)) return;
    if (e.error && e.error.name === "SessionError") return; // an old page after a restart: the page says so itself
    record({ kind: "error", msg: cut(m, 300), stack: cut(e.error && e.error.stack, 3000) }, true);
  });
  window.addEventListener("unhandledrejection", (e) => {
    const r = e.reason;
    const raw = r && r.message != null ? r.message : String(r);
    if (r && r.name === "AbortError") return; // the user stopped something
    if (r && r.name === "SessionError") return; // an old page after a restart: the page says so itself
    const sv = parseServer(raw);
    record({ kind: "rejection", code: sv.code, msg: sv.msg, stack: cut(r && r.stack, 3000) }, true);
  });
  // roadmap 4b: lookups that only ask GitHub for a release list (the CUDA plan) fail when the network blocks it; the page already shows its own
  // "could not ask" state, so that is not a program error and must not open the report bar.
  const OPTIONAL = /\/engine\/cuda\/plan$/;
  const realFetch = window.fetch;
  window.fetch = async function (input, init) {
    let u, method = "GET";
    try {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      u = new URL(url, location.href);
      method = String((init && init.method) || (typeof input === "object" && input.method) || "GET").toUpperCase();
    } catch (e) { return realFetch.apply(this, arguments); }
    if (u.origin !== location.origin || u.pathname.indexOf("/api/report") === 0) return realFetch.apply(this, arguments);
    const path = lastApiPath(u.pathname);
    let resp;
    try {
      resp = await realFetch.apply(this, arguments);
    } catch (err) {
      if (!unloading && !(err && err.name === "AbortError")) record({ kind: "network", method, path, msg: cut(err && err.message, 200) }, true);
      throw err;
    }
    if (!resp.ok && resp.status !== 401 && !OPTIONAL.test(path)) {
      const status = resp.status;
      resp.clone().text().then((txt) => {
        const sv = parseServer(txt);
        const coded = /^err_/.test(sv.code);
        record({ kind: coded ? "code" : "http", code: sv.code, msg: sv.msg, status, method, path }, status >= 500 || coded);
      }).catch(() => record({ kind: "http", status, method, path }, status >= 500));
    }
    return resp;
  };

  // ---- the bar: in the page flow (never over the chat), never takes the focus, announced once
  function css() {
    const s = document.createElement("style");
    s.textContent = `
#rp-bar { display:flex; gap:10px; align-items:center; flex-wrap:wrap; padding:6px 16px; background:var(--warn); border-bottom:1px solid var(--warn-line); color:var(--fg); font-size:.92rem; }
#rp-bar[hidden] { display:none; }
#rp-bar .rp-msg { flex:1 1 12em; }
#rpdlg form { padding:16px 20px; }
#rpdlg label.rp-l { display:block; margin-top:12px; font-weight:600; }
#rpdlg label.rp-l[hidden] { display:none; }
#rpdlg textarea { width:100%; box-sizing:border-box; resize:vertical; font-family:ui-monospace,Consolas,monospace; font-size:.85rem; }
#rpdlg textarea:disabled { opacity:.55; }
#rpdlg .rp-row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-top:14px; }
#rpdlg a.rp-a { display:inline-block; background:var(--accent); color:var(--accent-fg); border-radius:8px; padding:8px 16px; text-decoration:none; }
#rpdlg a.rp-a.sec { background:var(--card); color:var(--fg); border:1px solid var(--field); }
#rpdlg a.rp-a[aria-disabled="true"] { opacity:.55; }
`;
    document.head.appendChild(s);
  }
  function el(tag, attrs, kids) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) { if (k === "text") e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); }
    (kids || []).forEach((c) => e.appendChild(c));
    return e;
  }
  const i18n = (tag, key, attrs) => el(tag, Object.assign({ "data-i18n": key, text: tt(key) }, attrs || {}));

  // "Include my last runs (no content)": shown only when the run log is on and not empty; off until the user ticks it (D473, docs/specs/run-log.md)
  function runlogBox() {
    const cb = el("input", { type: "checkbox", id: "rp-i-runlog" });
    cb.onchange = scheduleLink;
    return cb;
  }
  async function showRunlogBox() {
    const l = dlg.querySelector("#rp-runlog-l"), cb = dlg.querySelector("#rp-i-runlog");
    cb.checked = false; l.hidden = true;
    try {
      const j = await (await api("/runlog?limit=1")).json();
      l.hidden = !(j && j.enabled && Array.isArray(j.entries) && j.entries.length);
    } catch (e) { /* an old server, a device of the network or no log: the box stays hidden */ }
  }

  function build() {
    if (bar) return;
    css();
    bar = el("div", { id: "rp-bar", hidden: "" }, [
      i18n("span", "rp_bar_text", { class: "rp-msg" }),
      i18n("button", "rp_bar_btn", { type: "button", id: "rp-bar-open", class: "btn sm" }),
      i18n("button", "rp_bar_dismiss", { type: "button", id: "rp-bar-x", class: "btn sec sm" }),
    ]);
    const header = document.querySelector("header");
    header.parentNode.insertBefore(bar, header.nextSibling);
    bar.querySelector("#rp-bar-open").onclick = () => openDialog(false);
    bar.querySelector("#rp-bar-x").onclick = () => { bar.hidden = true; if (crash) dismissCrash(); };

    const block = (id, titleKey, checkable, rows) => {
      const kids = [];
      if (checkable) {
        const cb = el("input", { type: "checkbox", id: "rp-i-" + id, checked: "" });
        cb.onchange = () => { dlg.querySelector("#rp-" + id).disabled = !cb.checked; scheduleLink(); };
        kids.push(el("label", { class: "rp-l", for: "rp-i-" + id }, [cb, document.createTextNode(" "), i18n("span", "rp_inc"), document.createTextNode(": "), i18n("span", titleKey, { id: "rp-t-" + id })]));
      } else {
        kids.push(i18n("label", titleKey, { class: "rp-l", for: "rp-" + id }));
      }
      const ta = el("textarea", Object.assign({ id: "rp-" + id, rows: String(rows), dir: "auto", spellcheck: "false" }, checkable ? { "aria-labelledby": "rp-t-" + id } : {})); // the label of a checkable block points to its checkbox, so the text area is named by the title span
      ta.oninput = scheduleLink;
      kids.push(ta);
      return kids;
    };
    const what = el("textarea", { id: "rp-what", rows: "3", dir: "auto" });
    what.oninput = scheduleLink;
    const open = i18n("a", "rp_open", { id: "rp-open", class: "rp-a", target: "_blank", rel: "noopener noreferrer", href: "#", "aria-disabled": "true" });
    open.onclick = (ev) => {
      if (!lastLink || open.getAttribute("aria-disabled") === "true") { ev.preventDefault(); return; }
      if (lastLink.clipboard) { copy(lastLink.text); note(tt("rp_long_copied")); } // the link carries a shortened text: the clipboard holds everything
    };
    const search = i18n("a", "rp_search", { id: "rp-search", class: "rp-a sec", target: "_blank", rel: "noopener noreferrer", href: "#" });
    const copyBtn = i18n("button", "rp_copy", { type: "button", id: "rp-copy", class: "btn sec" });
    copyBtn.onclick = () => { if (lastLink) { copy(lastLink.text); note(tt("rp_copied")); } };
    const close = i18n("button", "rp_close", { type: "button", id: "rp-close", class: "btn sec" });
    close.onclick = () => dlg.close();
    dlg = el("dialog", { id: "rpdlg", "aria-labelledby": "rp-title" }, [
      el("form", { class: "mi", id: "rp-form", novalidate: "" }, [].concat(
        [i18n("h2", "rp_title", { id: "rp-title", tabindex: "-1" }), i18n("p", "rp_intro", { class: "hint" })],
        [i18n("label", "rp_what", { class: "rp-l", for: "rp-what" }), what],
        block("error", "rp_b_error", false, 6),
        block("system", "rp_b_system", true, 7),
        block("stack", "rp_b_stack", true, 6),
        block("events", "rp_b_events", true, 6),
        [el("label", { class: "rp-l", id: "rp-runlog-l", for: "rp-i-runlog", hidden: "" }, [runlogBox(), document.createTextNode(" "), i18n("span", "rl_report_include")])],
        [i18n("p", "rp_long", { id: "rp-long", class: "hint", hidden: "" }), el("p", { id: "rp-note", class: "hint" })],
        [el("div", { class: "rp-row" }, [open, copyBtn, search, close])]
      )),
    ]);
    dlg.querySelector("#rp-form").onsubmit = (e) => e.preventDefault();
    document.body.appendChild(dlg);
  }

  function showBar(ev) {
    build();
    const k = keyOf(ev);
    if (seen.has(k)) return;
    seen.add(k);
    if (!bar.hidden) return; // already visible: one announcement per episode
    bar.hidden = false;
    if (typeof announce === "function") announce(tt("rp_bar_text") + " " + tt("rp_bar_btn"));
  }

  function note(msg) { const n = dlg && dlg.querySelector("#rp-note"); if (n) n.textContent = msg; if (typeof announce === "function") announce(msg); }
  function copy(text) {
    try { navigator.clipboard.writeText(text).catch(() => fallbackCopy(text)); } catch (e) { fallbackCopy(text); }
  }
  function fallbackCopy(text) {
    const ta = el("textarea", { style: "position:fixed;opacity:0" });
    ta.value = text; dlg.appendChild(ta); ta.select();
    try { document.execCommand("copy"); } catch (e) { /* the text is on screen: the user can copy it */ }
    ta.remove();
  }

  const val = (id) => dlg.querySelector("#" + id);
  const checked = (id) => val("rp-i-" + id).checked;
  function scheduleLink() { clearTimeout(timer); timer = setTimeout(refreshLink, 250); }
  async function refreshLink() {
    const open = val("rp-open");
    try {
      const r = await post("/report/link", {
        title: dlg.dataset.title || "Problem",
        what: val("rp-what").value,
        system: val("rp-system").value, error: val("rp-error").value, stack: val("rp-stack").value, events: val("rp-events").value,
        include_system: checked("system"), include_stack: checked("stack"), include_events: checked("events"),
        include_runlog: !val("rp-runlog-l").hidden && val("rp-i-runlog").checked,
      });
      lastLink = await r.json();
      open.href = lastLink.url;
      open.removeAttribute("aria-disabled");
      val("rp-long").hidden = !lastLink.clipboard;
    } catch (e) {
      lastLink = null;
      open.setAttribute("aria-disabled", "true");
      note(tt("rp_failed"));
    }
  }

  async function openDialog(fromCrash) {
    build();
    let events;
    if (fromCrash && crash) events = [crash];
    else {
      const now = Date.now();
      const list = EV.filter((e) => e !== trigger);
      if (trigger) list.push(trigger);
      events = list.map((e) => ({ kind: e.kind, code: e.code || "", msg: e.msg || "", stack: e.stack || "", status: e.status || 0, method: e.method || "", path: e.path || "", ago: Math.max(0, Math.round((now - e.t) / 1000)) }));
    }
    if (!events.length) return;
    let p;
    try {
      p = await (await post("/report/prepare", { events })).json();
    } catch (e) {
      // visible, not only announced: a click must never seem to do nothing (a lost session already shows its own banner)
      if (!(e && e.name === "SessionError")) { const m = bar && bar.querySelector(".rp-msg"); if (m) m.textContent = tt("rp_failed"); }
      if (typeof announce === "function") announce(tt("rp_failed"));
      return;
    }
    dlg.dataset.title = p.title;
    val("rp-what").value = "";
    for (const k of ["system", "error", "stack", "events"]) val("rp-" + k).value = p.blocks[k];
    for (const k of ["system", "stack", "events"]) { val("rp-i-" + k).checked = true; val("rp-" + k).disabled = false; }
    val("rp-search").href = typeof safeHref === "function" ? safeHref(p.search_url) : "#";
    val("rp-note").textContent = "";
    await showRunlogBox();
    lastLink = null;
    val("rp-open").setAttribute("aria-disabled", "true");
    dlg.showModal();
    val("rp-title").focus();
    refreshLink();
  }

  async function dismissCrash() {
    crash = null;
    try { await post("/report/dismiss", {}); } catch (e) { /* the record stays for the next start */ }
  }

  // the last crash of the server (written by the panic hook), offered once at the start
  async function checkCrash() {
    try {
      const r = await api("/report/last-crash");
      const c = await r.json();
      if (!c || c.kind !== "crash") return;
      crash = c;
      build();
      bar.querySelector(".rp-msg").textContent = tt("rp_crash_text");
      bar.querySelector("#rp-bar-open").textContent = tt("rp_crash_btn");
      bar.querySelector("#rp-bar-open").onclick = () => openDialog(true);
      bar.hidden = false;
      if (typeof announce === "function") announce(tt("rp_crash_text") + " " + tt("rp_crash_btn"));
    } catch (e) { /* no token yet or the server is gone: nothing to offer */ }
  }

  document.addEventListener("DOMContentLoaded", () => {
    build();
    // the first status polls of the main script have run by now; wait a moment so that the token is set
    setTimeout(checkCrash, 1500);
    const lang = document.getElementById("lang");
    if (lang) lang.addEventListener("change", () => {
      // the main script re-translates data-i18n; the texts that depend on a state are redone here
      if (crash) { bar.querySelector(".rp-msg").textContent = tt("rp_crash_text"); bar.querySelector("#rp-bar-open").textContent = tt("rp_crash_btn"); }
    });
  });

  // for the headless check of the build (see D143): the page can be asked what it holds without opening anything
  window.__buritiReport = { events: () => EV.slice(), open: () => openDialog(false) };
})();
