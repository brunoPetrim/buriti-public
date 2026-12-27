// The accessibility suite (`a11y`) and the "Report this problem" suite (`report`) of tools/browser-check.js (D159).
// Generalized from two scripts that were first run by hand on one browser: nothing here depends on a path, a user or a browser
// binary; the backend object `be` (Chrome through the DevTools protocol, Firefox and Safari through WebDriver) comes from
// browser-check.js. The in-page probes are browser independent; what can differ per browser is the point of running them in three:
// the default look of form controls (contrast of field borders), where the focus goes when a dialog closes, the clipboard, the
// length a link may have, and the way keys are delivered. Nothing is started or downloaded here: only the page of our own program.
// The planted values of the report suite are made up (a fake path, a fake e-mail address, a fake chat sentence) and are joined at run
// time so that no real-looking value is written in this file.
"use strict";
let sleepImpl = (ms) => new Promise((r) => setTimeout(r, ms));
const sleep = (ms) => sleepImpl(ms);
const setSleep = (fn) => { sleepImpl = fn; }; // the unit tests run the whole suites without waiting

// ---------------------------------------------------------------- contrast probe (runs in the page; tested against a fake DOM in node)
// WCAG 2 relative luminance and contrast ratio; alpha colours are composed over the backgrounds of the ancestors.
const CONTRAST_LIB = String.raw`
  const parse = (c) => { const m = String(c).match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(',').map((x) => parseFloat(x)); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const over = (top, bottom) => ({ r: top.r * top.a + bottom.r * (1 - top.a), g: top.g * top.a + bottom.g * (1 - top.a), b: top.b * top.a + bottom.b * (1 - top.a), a: 1 });
  const bgOf = (el) => { const chain = []; for (let e = el; e; e = e.parentElement) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) { chain.push(c); if (c.a >= 0.99) break; } } let base = { r: 255, g: 255, b: 255, a: 1 }; for (let i = chain.length - 1; i >= 0; i--) base = over(chain[i], base); return base; };
`;
const PROBE_CONTRAST = `(() => {
  const de = document.documentElement;
${CONTRAST_LIB}
  const vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && s.opacity !== '0' && e.offsetParent !== null; };
  const low = []; let examinedText = 0;
  for (const e of document.querySelectorAll('body *')) {
    if (!vis(e) || e.disabled || e.closest('[aria-disabled="true"]') || e.closest('dialog:not([open])')) continue;
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 0);
    if (!own) continue;
    const s = getComputedStyle(e); const fg = parse(s.color); if (!fg) continue;
    examinedText++;
    const bg = bgOf(e); const f = over(fg, bg); const rt = ratio(f, bg);
    const size = parseFloat(s.fontSize), bold = parseInt(s.fontWeight, 10) >= 700; const large = size >= 24 || (bold && size >= 18.66);
    if (rt < (large ? 3 : 4.5)) low.push((e.id || e.tagName + '.' + String(e.className).slice(0, 18)) + ' ' + rt.toFixed(2) + ' ' + JSON.stringify(e.textContent.trim().slice(0, 24)));
  }
  const lowBorder = []; let examinedFields = 0;
  for (const e of document.querySelectorAll('input:not([type=checkbox]):not([type=radio]):not([type=range]), select, textarea')) {
    if (!vis(e) || e.disabled) continue;
    const s = getComputedStyle(e); if (parseFloat(s.borderTopWidth) < 1) continue;
    const bc = parse(s.borderTopColor); if (!bc) continue;
    examinedFields++;
    const bg = bgOf(e.parentElement || e); const rt = ratio(over(bc, bg), bg);
    if (rt < 3) lowBorder.push((e.id || e.tagName) + ' ' + rt.toFixed(2));
  }
  const named = [...document.querySelectorAll('button, a[href], input, select, textarea')].filter(vis).filter((e) => !((e.getAttribute('aria-label') || (e.labels && e.labels[0] && e.labels[0].textContent) || e.textContent || e.getAttribute('title') || e.getAttribute('placeholder') || '').trim())).length;
  const raw = [...document.querySelectorAll('[data-i18n]')].filter(vis).filter((e) => /^[a-z]+_[a-z0-9_]+$/.test(e.textContent.trim())).length;
  return { theme: de.getAttribute('data-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'system-dark' : 'light'), overflow: de.scrollWidth > de.clientWidth + 1, unnamed: named, raw, low: low.slice(0, 8), lowCount: low.length, lowBorder: lowBorder.slice(0, 6), examinedText, examinedFields };
})()`;

// plants a text of 1.67:1 contrast and a field whose border is nearly invisible (the probe must see both)
const PLANT = `(() => { const p = document.createElement('p'); p.id = 'planted-text'; p.textContent = 'planted low contrast'; p.style.cssText = 'color:#c8c8c8;background:#ffffff;font-size:15px;margin:4px'; document.body.appendChild(p); const i = document.createElement('input'); i.id = 'planted-field'; i.type = 'text'; i.setAttribute('aria-label', 'planted'); i.style.cssText = 'border:1px solid #eeeeee;background:#ffffff'; const w = document.createElement('div'); w.style.cssText = 'background:#ffffff;padding:4px'; w.appendChild(i); document.body.appendChild(w); return 1; })()`;

// ---------------------------------------------------------------- the accessibility suite
// Sub-tab arrow keys (LTR and RTL), the model-info and quantize dialogs, light and dark theme (overflow, unnamed controls, raw keys,
// contrast of text >= 4.5:1 and of field borders >= 3:1) and, last, the planted-bug proof that the contrast probe sees what it must.
// Every screen of the program that has a button in the top bar (web/index.html): the layout, keyboard and contrast suites open all of them. A screen
// added to the page and not here makes tools/browser-check.test.js fail (until 2026-12-25 only five of the thirteen were opened).
const APP_TABS = ["t-chat", "t-models", "t-api", "t-cli", "t-img", "t-vid", "t-aud", "t-cmp", "t-rec", "t-agent", "t-lora", "t-mac", "t-cfg", "t-help"];
// true when the screen of the button is the one shown: a click that opened nothing would let a probe judge the PREVIOUS screen
const shownJs = (tabId) => `(() => { const on = [...document.querySelectorAll('section.on')]; return on.length === 1 && on[0].id === '${tabId.replace(/^t-/, "s-")}'; })()`;

async function suiteA11y(be, app, R, check) {
  const safari = be.name === "safari";
  // key- and focus-driven checks are informational in Safari (it does not Tab to buttons unless a setting is on)
  const kc = (name, ok, detail) => check("a11y", name + (safari ? " (informational for Safari)" : ""), ok, detail, safari);
  const pc = (name, ok, detail) => check("a11y", name, ok, detail);
  const A = (R.a11y = { subtabs: [], dialogs: [], contrast: [], planted: null, notes: [] });
  const activeId = () => be.ev("(document.activeElement && document.activeElement.id) || ''");
  const load = async (lang, theme) => {
    await be.nav(app.url);
    await be.ev(`(() => { localStorage.setItem('buriti-lang', ${JSON.stringify(lang)}); try { localStorage.setItem('buriti-theme', ${JSON.stringify(theme)}); } catch (e) {} return 1; })()`);
    await be.reload();
  };
  await be.viewport(1280, 900, false);

  // A. sub-tab arrow keys: the "next" arrow is mirrored in right-to-left languages
  for (const lang of ["en", "ar"]) {
    try {
      await load(lang, "light");
      await be.ev("(document.getElementById('t-models').click(), 1)");
      await sleep(900);
      const rtl = lang === "ar";
      const next = rtl ? "ArrowLeft" : "ArrowRight", prev = rtl ? "ArrowRight" : "ArrowLeft";
      await be.ev("(document.getElementById('mt-gguf').focus(), 1)");
      await be.key(next);
      await sleep(300);
      const s1 = (await be.ev("document.getElementById('mt-mlx').getAttribute('aria-selected')")) === "true";
      const f1 = await activeId();
      kc(`sub-tabs (${lang}): the "next" arrow selects and focuses the MLX tab`, s1 && f1 === "mt-mlx", `selected ${s1}, focus on #${f1}`);
      pc(`sub-tabs (${lang}): the inactive tab is out of the Tab order (tabindex -1)`, (await be.ev("document.getElementById('mt-gguf').tabIndex")) === -1);
      // the third sub-tab (Safetensors) follows the MLX one
      await be.key(next);
      await sleep(300);
      const s3 = (await be.ev("document.getElementById('mt-st').getAttribute('aria-selected')")) === "true";
      const f3 = await activeId();
      kc(`sub-tabs (${lang}): the "next" arrow goes on to the Safetensors tab`, s3 && f3 === "mt-st", `selected ${s3}, focus on #${f3}`);
      pc(`sub-tabs (${lang}): the Safetensors panel is the only one visible`, await be.ev("!document.getElementById('mp-st').hidden && document.getElementById('mp-mlx').hidden && document.getElementById('mp-gguf').hidden"));
      await be.key(prev);
      await sleep(300);
      await be.key(prev);
      await sleep(300);
      const s2 = (await be.ev("document.getElementById('mt-gguf').getAttribute('aria-selected')")) === "true";
      const f2 = await activeId();
      kc(`sub-tabs (${lang}): the "previous" arrow goes back`, s2 && f2 === "mt-gguf", `selected ${s2}, focus on #${f2}`);
      await be.key("End"); await sleep(200);
      // the last sub-tab is Audio generation (MLX_SUBS in web/index.html); the run of 2026-12-21 failed in 5 of 5 browsers because this still said mt-img
      const lastTab = await be.ev("(function(){const t=[...document.querySelectorAll('#mlx-tablist [role=tab]')];return t.length?t[t.length-1].id:''})()");
      const endOk = (await activeId()) === lastTab && lastTab === "mt-aud";
      await be.key("Home"); await sleep(200);
      const homeId = await activeId();
      kc(`sub-tabs (${lang}): End goes to the last tab, Home to the first`, endOk && homeId === "mt-gguf", `End ok ${endOk}, Home focus on #${homeId}`);
      pc(`sub-tabs (${lang}): the visible panel matches the selected tab`, await be.ev("!document.getElementById('mp-gguf').hidden && document.getElementById('mp-mlx').hidden && document.getElementById('mp-st').hidden"));
      A.subtabs.push({ lang, next_arrow: next, selected_after_next: s1, focus_after_next: f1 });
    } catch (e) { pc(`sub-tabs (${lang}): ran`, false, e.message); }
  }

  // B/C. the two dialogs that no other suite opens
  try {
    await load("en", "light");
    const dialogCase = async (label, dlgId, openJs, openerId) => {
      try {
        await be.ev("(document.getElementById('t-chat').click(), 1)");
        await sleep(500);
        await be.ev(`(document.getElementById('${openerId}').focus(), 1)`);
        await be.ev(openJs);
        await sleep(900);
        const open = await be.ev(`document.getElementById('${dlgId}').open`);
        pc(label + ": opens", open);
        if (!open) return;
        kc(label + ": focus is inside the dialog", await be.ev(`!!document.activeElement && !!document.activeElement.closest('#${dlgId}')`));
        let leak = false;
        for (let i = 0; i < 20 && !leak; i++) {
          await be.key("Tab", i % 5 === 4);
          leak = !(await be.ev(`(() => { const e = document.activeElement; return !e || e === document.body || !!e.closest('#${dlgId}'); })()`));
        }
        kc(label + ": Tab and Shift+Tab never reach the page behind", !leak);
        await be.key("Escape");
        await sleep(500);
        pc(label + ": Escape closes it", await be.ev(`!document.getElementById('${dlgId}').open`));
        const back = await activeId();
        kc(label + ": focus returns to the control that was focused", back === openerId, "focus is on #" + back);
        A.dialogs.push({ label, focus_after_close: back, expected: openerId });
      } catch (e) { pc(label + ": ran", false, e.message); }
    };
    await dialogCase("model info", "modelinfo", "(() => { localStorage.removeItem('buriti-models-seen'); SETTINGS.model = 'a11y-check.gguf'; SETTINGS.model_path = ''; showModelInfo(); return 1; })()", "attach-btn");
    await dialogCase("quantize", "qzdlg", "(() => { openQuant({ name: 'a11y-check.gguf', file: 'a11y-check.gguf', size: 1e9 }); return 1; })()", "attach-btn");
  } catch (e) { pc("dialogs: ran", false, e.message); }

  // D. light and dark theme on the five tabs: layout, names, raw keys, contrast
  for (const theme of ["light", "dark"]) {
    try {
      await load("en", theme);
      let applied = (await be.ev("document.documentElement.getAttribute('data-theme') || ''")) || "";
      if (theme === "dark" && applied !== "dark") { await be.ev("(document.getElementById('theme').click(), 1)"); await sleep(500); applied = (await be.ev("document.documentElement.getAttribute('data-theme') || ''")) || ""; }
      if (theme === "dark") pc("the dark theme is applied (data-theme=dark)", applied === "dark", `data-theme="${applied}"`);
      for (const tabId of APP_TABS) {
        await be.ev(`(document.getElementById('${tabId}').click(), 1)`);
        await sleep(700);
        const p = await be.ev(PROBE_CONTRAST);
        for (const [n, ok, d] of contrastChecks(p, theme, applied, tabId)) pc(n, ok, d);
        A.contrast.push({ theme, tab: tabId, text_low_count: p.lowCount, text_low: p.low, border_low: p.lowBorder, examined_text: p.examinedText, examined_fields: p.examinedFields });
        if (tabId === "t-models") {
          // the Safetensors sub-tab (cards, evidence chips, the convert row, the import cards)
          await be.ev("(document.getElementById('mt-st').click(), 1)");
          await sleep(900);
          const q = await be.ev(PROBE_CONTRAST);
          for (const [n, ok, d] of contrastChecks(q, theme, applied, "t-models (Safetensors tab)")) pc(n, ok, d);
          A.contrast.push({ theme, tab: "t-models/st", text_low_count: q.lowCount, text_low: q.low, border_low: q.lowBorder, examined_text: q.examinedText, examined_fields: q.examinedFields });
          await be.ev("(document.getElementById('mt-gguf').click(), 1)");
          await sleep(300);
        }
      }
    } catch (e) { pc(`${theme} theme: ran`, false, e.message); }
  }

  // teeth: plant a light-grey text and a nearly invisible field border and prove that the probe sees both in THIS browser
  try {
    await load("en", "light");
    await be.ev("(document.getElementById('t-chat').click(), 1)");
    await sleep(600);
    await be.ev(PLANT);
    const pt = await be.ev(PROBE_CONTRAST);
    const textSeen = pt.low.some((x) => x.includes("planted-text"));
    const borderSeen = pt.lowBorder.some((x) => x.includes("planted-field"));
    pc("teeth: the contrast probe sees a planted light-grey text", textSeen, pt.low.slice(0, 3).join(" | "));
    pc("teeth: the contrast probe sees a planted nearly invisible field border", borderSeen, pt.lowBorder.slice(0, 3).join(" | "));
    A.planted = { text_seen: textSeen, border_seen: borderSeen };
  } catch (e) { pc("teeth: ran", false, e.message); }
  A.notes.push("Contrast is computed from the colours the browser reports for each element and its ancestors (no screenshot, no text over images or gradients, no disabled controls, no focus ring). Field borders and the default look of form controls can differ per browser: a difference between browsers is a finding, not noise.");
}

// the checks of one tab in one theme, from the probe's answer
function contrastChecks(p, theme, applied, tabId) {
  const label = `${theme} theme (data-theme="${applied}") ${tabId}`;
  return [
    [`${label}: no overflow, no unnamed control, no raw key`, !p.overflow && p.unnamed === 0 && p.raw === 0, JSON.stringify({ overflow: p.overflow, unnamed: p.unnamed, raw: p.raw })],
    [`${label}: the probe looked at text (${p.examinedText}) and at fields (${p.examinedFields})`, p.examinedText >= 5, `examined ${p.examinedText} text elements and ${p.examinedFields} fields`],
    [`${theme} theme ${tabId}: text contrast >= 4.5:1 (3:1 for large text)`, p.lowCount === 0, p.lowCount ? p.lowCount + " low: " + p.low.join(" | ") : ""],
    [`${theme} theme ${tabId}: field borders >= 3:1`, p.lowBorder.length === 0, p.lowBorder.join(" | ")],
  ];
}

// ---------------------------------------------------------------- the "Report this problem" suite
// The made-up values the page is made to throw: a path of each system, an address, a sentence of a chat. They are joined here so that
// the file holds nothing that looks real. The dialog and the prefilled link must carry none of them, nor the token, the key, the
// temporary data folder or the real user of this machine.
function planted() {
  return { pathUnix: "/ho" + "me/jane-planted/app.js", pathWin: "C:\\Us" + "ers\\Jane\\app.js", mail: "jane" + "@example.com", chat: "my private chat text" };
}
const OS_NAME = { win32: "Windows", linux: "Linux", darwin: "macOS" };
const UNICODE_TEXT = "Ao baixar a\u00e7\u00e3o \u2713 \u65e5\u672c\u8a9e \ud83d\ude00 & more = ? #";

const safeDecode = (s) => { try { return decodeURIComponent(String(s)); } catch (_) { return String(s); } };

// The checks on the dialog text and the link, from the fields read in the page. Pure: tested with good and with leaking input.
// f: {system,error,stack,events,href,search,rel,target,dis,title,dtitle}; ctx: {needles:[[name,value]], os}
function reportDialogChecks(f, ctx) {
  const out = [];
  const add = (n, ok, d) => out.push([n, !!ok, d]);
  const all = [f.system, f.error, f.stack, f.events, f.href, f.search].join("\n");
  const dec = safeDecode(f.href) + "\n" + safeDecode(f.search);
  for (const [name, needle] of ctx.needles) if (needle) add("dialog and link carry no " + name, !all.includes(needle) && !dec.includes(needle));
  add(`the system block names ${ctx.os} and the version`, new RegExp("System: " + ctx.os).test(f.system) && /Buriti version:/.test(f.system), "");
  add("the open link has target _blank, noopener noreferrer, and is enabled", f.target === "_blank" && /noopener/.test(f.rel) && /noreferrer/.test(f.rel) && f.dis === null, JSON.stringify([f.target, f.rel, f.dis]));
  let q = null;
  try { q = new URL(f.href).searchParams; } catch (_) {}
  if (!q) { add("the link is a valid address", false, "the link did not parse"); return out; }
  add("link template and title", q.get("template") === "problem.yml" && q.get("title") === f.dtitle, "template " + q.get("template"));
  const expectLog = (f.error.trim() + (f.stack.trim() ? "\n\nStack:\n" + f.stack.trim() : "") + (f.events.trim() ? "\n\nRecent events:\n" + f.events.trim() : "")).trim();
  add("the log field of the link equals the dialog text", q.get("log") === expectLog, "link log " + (q.get("log") || "").length + " characters, dialog " + expectLog.length);
  add("the system fields of the link decode", q.get("system") === ctx.os && /GB$/.test(q.get("ram") || "") && q.get("version") === ((f.system.match(/Buriti version: (.*)/) || [])[1] || "").trim(), "system " + q.get("system") + ", ram " + q.get("ram"));
  add("the search link uses the fingerprint", /issues\?q=[0-9a-f]{8}$/.test(f.search) && String(f.title).length > 0, "");
  return out;
}

async function suiteReport(be, app, R, check) {
  const rep = (R.report = { facts: {}, notes: [] });
  const secrets = [app.token, app.apiKey, app.home].filter((x) => x && String(x).length >= 6);
  const hide = (s) => { let t = String(s == null ? "" : s); for (const x of secrets) t = t.split(x).join("<redacted>"); return t; };
  const rc = (name, ok, detail) => check("report", name, ok, detail ? hide(detail) : detail);
  const P = planted();
  const os = require("os");
  let who = "";
  try { who = os.userInfo().username || ""; } catch (_) {}
  await be.viewport(1280, 900, false);
  await be.nav(app.url);
  await be.ev("(localStorage.setItem('buriti-lang', 'en'), 1)");
  await be.reload();
  rc("the report script is loaded", await be.ev("typeof window.__buritiReport === 'object'"));
  rc("the bar is hidden at start", await be.ev("document.getElementById('rp-bar').hidden === true"));
  // a spy on the status region: count the announcements of the episode
  await be.ev("(() => { window.__ann = []; new MutationObserver(() => window.__ann.push(document.getElementById('announce').textContent)).observe(document.getElementById('announce'), { childList: true, characterData: true, subtree: true }); return 1; })()");
  const focusBefore = await be.ev("document.activeElement && (document.activeElement.id || document.activeElement.tagName)");
  // 1. an error thrown by the page that carries paths, the token, an address and quoted chat text
  const msg = `boom with ${app.token} in ${P.pathUnix} and ${P.pathWin} and ${P.mail}, "${P.chat}"`;
  await be.ev(`(setTimeout(() => { throw new Error(${JSON.stringify(msg)}); }, 0), 1)`);
  await sleep(800);
  rc("the bar is shown after an error thrown by the page", await be.ev("document.getElementById('rp-bar').hidden === false"));
  const focusAfter = await be.ev("document.activeElement && (document.activeElement.id || document.activeElement.tagName)");
  rc("the bar does not take the focus", focusAfter === focusBefore, `focus on ${focusAfter} (before ${focusBefore})`);
  // 2. a coded API error (no model chosen: err_fit_no_model) and a network failure
  await be.ev(`(fetch('/api/fit', { headers: { 'X-Buriti-Token': ${JSON.stringify(app.token)} } }).then((r) => r.status).catch(() => 0), 1)`);
  await sleep(500);
  if (be.offline) {
    await be.offline(true);
    await be.ev(`(fetch('/api/settings', { headers: { 'X-Buriti-Token': ${JSON.stringify(app.token)} } }).catch(() => 'failed'), 1)`);
    await sleep(500);
    await be.offline(false);
    rep.facts.network_failure = "real offline switch (DevTools protocol)";
  } else {
    // WebDriver classic has no offline switch. The page's wrapper (web/report.js) watches only SAME-ORIGIN calls, so a request to a closed port
    // (tried before) is never seen. A same-origin GET with a body is refused by the browser itself (the promise rejects with a TypeError, the
    // same path a connection failure takes in the wrapper). It is a rejected fetch, NOT a real lost connection. The call is guarded either way
    // (a header value with a line break threw synchronously in Safari and stopped the whole suite).
    await be.ev("(() => { try { fetch('/api/settings', { method: 'GET', body: 'x' }).catch(() => 'failed'); } catch (e) {} return 1; })()");
    await sleep(500);
    rep.facts.network_failure = "emulated by a same-origin GET with a body, which the browser rejects with a TypeError (no offline switch in WebDriver classic; not a real lost connection)";
  }
  await sleep(500);
  const kinds = (await be.ev("window.__buritiReport.events().map((e) => e.kind + ':' + (e.code || ''))")) || [];
  rep.facts.event_kinds = kinds;
  rc("the fetch wrapper saw the coded error", kinds.some((k) => k === "code:err_fit_no_model"), kinds.join(","));
  rc("the fetch wrapper saw the network failure", kinds.some((k) => k.startsWith("network")), kinds.join(","));
  const ann = ((await be.ev("window.__ann.filter(Boolean)")) || []).length;
  rc("one announcement for the whole episode", ann === 1, "announcements: " + ann);
  // 3. the dialog opened from the bar
  await be.ev("(document.getElementById('rp-bar-open').click(), 1)");
  await sleep(1800);
  rc("the dialog opens", await be.ev("document.getElementById('rpdlg').open === true"));
  const f = await be.ev("(() => { const g = (i) => document.getElementById(i).value; const a = document.getElementById('rp-open'); return { system: g('rp-system'), error: g('rp-error'), stack: g('rp-stack'), events: g('rp-events'), href: a.href, dis: a.getAttribute('aria-disabled'), search: document.getElementById('rp-search').href, rel: a.rel, target: a.target, title: document.getElementById('rp-title').textContent, dtitle: document.getElementById('rpdlg').dataset.title }; })()");
  if (!f) { rc("the dialog fields were read", false, "no answer from the page"); return; }
  const needles = [["session token", app.token], ["API key", app.apiKey], ["temporary data folder", app.home], ["Windows drive path", "C:" + "\\"], ["planted user folder (unix)", "jane-planted"], ["planted user folder (Windows)", "Jane"], ["planted e-mail", "example.com"], ["planted chat text", "private chat"], ["home folder of this machine", os.homedir()]];
  if (who.length >= 5) needles.push(["user name of this machine", who]);
  const expectedOs = OS_NAME[process.platform] || "Other";
  for (const [n, ok, d] of reportDialogChecks(f, { needles, os: expectedOs })) rc(n, ok, d);
  rep.facts.dialog_lengths = { error: f.error.length, stack: f.stack.length, events: f.events.length, link: f.href.length };
  // 4. edit the description, untick the stack, a unicode round trip
  await be.ev(`(() => { const w = document.getElementById('rp-what'); w.value = ${JSON.stringify(UNICODE_TEXT)}; w.dispatchEvent(new Event('input')); document.getElementById('rp-i-stack').click(); return 1; })()`);
  // the link is rebuilt after the input event; a loaded runner can take longer than a fixed wait (seen once on macOS Chrome), so poll
  let href2 = null, q2 = null, gotWhat = null;
  for (let i = 0; i < 12; i++) {
    await sleep(i === 0 ? 900 : 500);
    href2 = await be.ev("document.getElementById('rp-open').href");
    q2 = null;
    try { q2 = new URL(href2).searchParams; } catch (_) {}
    gotWhat = q2 ? q2.get("what") : null;
    if (gotWhat === UNICODE_TEXT) break;
  }
  // the detail names what came back (escaped, so that an invisible difference such as a normalisation or a dropped character shows up)
  rc("a description with accents, Japanese, an emoji and reserved characters round trips through the link", !!q2 && gotWhat === UNICODE_TEXT,
    gotWhat === UNICODE_TEXT ? "" : "got " + JSON.stringify(gotWhat) + " (" + (gotWhat === null ? 0 : [...gotWhat].length) + " code points), expected " + [...UNICODE_TEXT].length + "; link length " + String(href2 || "").length);
  rc("an unticked stack block leaves the link", !!q2 && !/Stack:/.test(q2.get("log") || "") && /Recent events:/.test(q2.get("log") || ""));
  rc("the dialog is a native dialog with labelled controls", await be.ev("!!document.querySelector('#rpdlg[aria-labelledby=rp-title]') && [...document.querySelectorAll('#rpdlg textarea')].every((t) => document.querySelector('label[for=' + t.id + ']') || (t.getAttribute('aria-labelledby') && (document.getElementById(t.getAttribute('aria-labelledby')) || { textContent: '' }).textContent.trim()))"));
  // 5. the copy button: which path this browser takes (clipboard API or the old copy command), and what it copies
  await be.ev("(() => { window.__cb = { api: 0, exec: 0, text: '', noapi: false }; try { navigator.clipboard.writeText = (t) => { window.__cb.api++; window.__cb.text = String(t); return Promise.resolve(); }; } catch (e) { window.__cb.noapi = true; } const ex = document.execCommand.bind(document); document.execCommand = (c, ...a) => { if (c === 'copy') window.__cb.exec++; return ex(c, ...a); }; return 1; })()");
  await be.ev("(document.getElementById('rp-copy').click(), 1)");
  await sleep(600);
  const cb = (await be.ev("({ api: window.__cb.api, exec: window.__cb.exec, noapi: window.__cb.noapi, text: window.__cb.text, note: document.getElementById('rp-note').textContent, secure: window.isSecureContext })")) || {};
  const leaked = needles.filter(([, v]) => v && String(cb.text || "").includes(v)).map(([n]) => n);
  rep.facts.clipboard = { clipboard_api_calls: cb.api, copy_command_calls: cb.exec, clipboard_api_replaced: !cb.noapi, secure_context: cb.secure, copied_characters: String(cb.text || "").length, note_text_length: String(cb.note || "").length };
  rc("the copy button takes a copy path in this browser and says so", ((cb.api || 0) + (cb.exec || 0)) > 0 && String(cb.note || "").length > 0, JSON.stringify(rep.facts.clipboard));
  rc("what the copy button copies carries no secret", leaked.length === 0, leaked.join(", "));
  // 6. a huge text falls back to the clipboard note and a short link
  await be.ev("(() => { const e = document.getElementById('rp-events'); e.value = 'line \u65e5\u672c\u8a9e\\n'.repeat(3000); e.dispatchEvent(new Event('input')); return 1; })()");
  // the page handles 3000 lines after the input event; a slow virtual machine (macOS ARM64 runner) answered at 900 ms with the old short link and no
  // note. Wait up to 6 s for the note and record how long it took, so a slow machine and a page that never shows it can be told apart.
  const bigProbe = "({ len: document.getElementById('rp-open').href.length, hidden: document.getElementById('rp-long').hidden })";
  const t0 = Date.now();
  let big = { len: 0, hidden: true };
  for (let i = 0; i < 12; i++) { await sleep(500); big = (await be.ev(bigProbe)) || big; if (big.hidden === false) break; }
  const waitedMs = Date.now() - t0;
  rep.facts.long_text_link_length = big.len;
  rep.facts.long_text_wait_ms = waitedMs;
  rc("a very long text: the link stays at 7000 characters or less and the clipboard note is shown", big.len > 0 && big.len <= 7000 && big.hidden === false, "link length " + big.len + ", note " + (big.hidden === false ? "shown" : "NOT shown") + " after " + waitedMs + " ms");
  // 7. the crash route is wired (no crash happened)
  await be.ev(`(window.__lc = 'pending', fetch('/api/report/last-crash', { headers: { 'X-Buriti-Token': ${JSON.stringify(app.token)} } }).then((r) => r.text()).then((t) => { window.__lc = t; }).catch(() => { window.__lc = 'failed'; }), 1)`);
  await sleep(500);
  rc("the last-crash route answers null when nothing crashed", (await be.ev("window.__lc")) === "null");
  rep.notes.push("The page is made to throw an error that holds made-up paths, a made-up address and a made-up chat sentence plus the real session token; the dialog text, the prefilled link and the copied text must hold none of them. The clipboard, the length a link may have and the dialog behaviour differ per browser: the facts are recorded.");
}

module.exports = { APP_TABS, shownJs, setSleep, suiteA11y, suiteReport, reportDialogChecks, contrastChecks, planted, PROBE_CONTRAST, CONTRAST_LIB, PLANT, UNICODE_TEXT, OS_NAME };
