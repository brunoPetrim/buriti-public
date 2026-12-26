// Tests of tools/browser-suites.js (D159) without a browser: the contrast probe is run against a FAKE DOM, the leak checks of the report
// suite against good and leaking input, and both whole suites against a scripted FAKE page driven through the same backend interface
// as Chrome, Firefox and Safari. Each "teeth" test plants a bug (a low-contrast text, a mirrored arrow that is not mirrored, a leaked
// token, a lost focus...) and shows that exactly the check that watches for it fails. Run: node --test tools/browser-suites.test.js
"use strict";
const test = require("node:test");
const assert = require("assert");
const os = require("os");
const S = require("./browser-suites.js");
const B = require("./browser-check.js");
S.setSleep(() => Promise.resolve()); // no real waiting: the fake page answers at once

// ------------------------------------------------------------------ a fake DOM, just enough for PROBE_CONTRAST
function makeDom(specs, opts = {}) {
  const els = [];
  const mk = (sp, parent) => {
    const e = {
      tagName: (sp.tag || "div").toUpperCase(), id: sp.id || "", className: sp.cls || "", parentElement: parent || null, spec: sp,
      textContent: sp.text || "", disabled: !!sp.disabled, offsetParent: sp.hidden ? null : {}, labels: null, type: sp.type || "",
      childNodes: sp.text ? [{ nodeType: 3, textContent: sp.text }] : [],
      getBoundingClientRect: () => ({ width: sp.hidden ? 0 : 100, height: sp.hidden ? 0 : 20, right: 100 }),
      getAttribute: (n) => (sp.attrs && sp.attrs[n]) || null,
      closest: (sel) => (sel.includes("aria-disabled") && sp.ariaDisabled ? e : sel.includes("dialog:not") && sp.inClosedDialog ? e : null),
    };
    els.push(e);
    for (const c of sp.children || []) mk(c, e);
    return e;
  };
  for (const sp of specs) mk(sp, null);
  const styleOf = (e) => ({
    color: e.spec.color || "rgb(0, 0, 0)", backgroundColor: e.spec.bg || "rgba(0, 0, 0, 0)", fontSize: (e.spec.size || 15) + "px", fontWeight: e.spec.weight || "400",
    visibility: "visible", display: e.spec.hidden ? "none" : "block", opacity: "1", borderTopWidth: (e.spec.border === undefined ? 0 : 1) + "px", borderTopColor: e.spec.border || "rgb(0, 0, 0)",
  });
  const document = {
    documentElement: { scrollWidth: 1000, clientWidth: 1000, getAttribute: () => opts.theme || null },
    querySelectorAll: (sel) => {
      if (sel === "body *") return els;
      if (sel.startsWith("input:not")) return els.filter((e) => ["INPUT", "SELECT", "TEXTAREA"].includes(e.tagName) && !["checkbox", "radio", "range"].includes(e.type));
      if (sel.startsWith("button, a[href]")) return els.filter((e) => ["BUTTON", "A", "INPUT", "SELECT", "TEXTAREA"].includes(e.tagName));
      return [];
    },
  };
  return { document, getComputedStyle: (e) => styleOf(e), matchMedia: () => ({ matches: false }) };
}
const probeIn = (dom, code = S.PROBE_CONTRAST) => new Function("document", "getComputedStyle", "matchMedia", "return " + code)(dom.document, dom.getComputedStyle, dom.matchMedia);
const GOOD = [
  { tag: "p", id: "a", text: "A normal paragraph", color: "rgb(30, 30, 30)", bg: "rgb(255, 255, 255)" },
  { tag: "p", id: "b", text: "Another one", color: "rgb(30, 30, 30)", bg: "rgb(255, 255, 255)" },
  { tag: "div", id: "wrap", bg: "rgb(255, 255, 255)", children: [{ tag: "input", id: "f1", border: "rgb(110, 110, 110)", type: "text", attrs: { "aria-label": "x" } }] },
];

test("the probes are valid JavaScript expressions", () => {
  for (const p of [S.PROBE_CONTRAST, S.PLANT]) assert.doesNotThrow(() => new Function("return " + p), "must parse");
});

test("contrast probe on a fake DOM: a clean page is clean and the probe says how much it examined", () => {
  const r = probeIn(makeDom(GOOD));
  assert.strictEqual(r.lowCount, 0);
  assert.deepStrictEqual(r.lowBorder, []);
  assert.ok(r.examinedText >= 2 && r.examinedFields === 1, JSON.stringify(r));
});

test("contrast probe: a planted light-grey text (1.67:1) and a planted nearly invisible border are both seen", () => {
  const bad = [...GOOD, { tag: "p", id: "planted-text", text: "planted low contrast", color: "rgb(200, 200, 200)", bg: "rgb(255, 255, 255)" },
    { tag: "div", bg: "rgb(255, 255, 255)", children: [{ tag: "input", id: "planted-field", border: "rgb(238, 238, 238)", type: "text" }] }];
  const r = probeIn(makeDom(bad));
  assert.ok(r.low.some((x) => x.startsWith("planted-text 1.6")), r.low.join("|"));
  assert.ok(r.lowBorder.some((x) => x.startsWith("planted-field 1.1")), r.lowBorder.join("|"));
});

test("contrast probe: large text needs only 3:1, alpha colours are composed, hidden / disabled / closed-dialog content is skipped", () => {
  const mid = "rgb(140, 140, 140)"; // about 3.4:1 on white
  const r = probeIn(makeDom([
    { tag: "p", id: "small", text: "small mid grey", color: mid, bg: "rgb(255, 255, 255)", size: 15 },
    { tag: "h1", id: "large", text: "large mid grey", color: mid, bg: "rgb(255, 255, 255)", size: 28 },
    { tag: "p", id: "alpha", text: "translucent black on white", color: "rgba(0, 0, 0, 0.9)", bg: "rgb(255, 255, 255)" },
    { tag: "p", id: "gone", text: "hidden", color: "rgb(250, 250, 250)", bg: "rgb(255, 255, 255)", hidden: true },
    { tag: "button", id: "dis", text: "disabled", color: "rgb(250, 250, 250)", bg: "rgb(255, 255, 255)", disabled: true },
    { tag: "p", id: "cd", text: "closed dialog", color: "rgb(250, 250, 250)", bg: "rgb(255, 255, 255)", inClosedDialog: true },
  ]));
  assert.deepStrictEqual(r.low.map((x) => x.split(" ")[0]), ["small"], r.low.join("|"));
});

test("contrast probe: dark theme colours (light text on a dark background) pass; the same text on a light background fails", () => {
  const dark = probeIn(makeDom([{ tag: "p", id: "d", text: "light on dark", color: "rgb(230, 230, 230)", bg: "rgb(20, 20, 20)" }], { theme: "dark" }));
  assert.strictEqual(dark.lowCount, 0);
  assert.strictEqual(dark.theme, "dark");
  const wrong = probeIn(makeDom([{ tag: "p", id: "d", text: "light on light", color: "rgb(230, 230, 230)", bg: "rgb(250, 250, 250)" }]));
  assert.strictEqual(wrong.lowCount, 1);
});

test("TEETH: a probe with a wrong luminance formula or a wrong threshold is caught by these tests", () => {
  const planted = [...GOOD, { tag: "p", id: "planted-text", text: "planted low contrast", color: "rgb(200, 200, 200)", bg: "rgb(255, 255, 255)" }];
  // (1) a wrong coefficient: the ratio of black on white is no longer 21, so the planted text is mis-judged
  const badLum = S.PROBE_CONTRAST.replace("0.2126 * f(c.r)", "0.9 * f(c.r)");
  assert.notStrictEqual(badLum, S.PROBE_CONTRAST);
  const r1 = probeIn(makeDom(planted), badLum);
  const ratioOf = (r) => +(r.low.find((x) => x.startsWith("planted-text")) || "planted-text 0").split(" ")[1];
  assert.notStrictEqual(ratioOf(r1), ratioOf(probeIn(makeDom(planted))), "the wrong formula changes the number the test pins");
  assert.ok(Math.abs(ratioOf(probeIn(makeDom(planted))) - 1.67) < 0.02, "the real formula gives 1.67 for #c8c8c8 on white");
  // (2) a threshold of 1.0 lets the planted text through: the "sees a planted text" check would then fail
  const lax = S.PROBE_CONTRAST.replace("rt < (large ? 3 : 4.5)", "rt < 1.0");
  assert.ok(!probeIn(makeDom(planted), lax).low.some((x) => x.startsWith("planted-text")));
  // (3) a probe that never looks at borders
  const blind = S.PROBE_CONTRAST.replace("if (rt < 3) lowBorder.push", "if (rt < 0) lowBorder.push");
  const withField = [...GOOD, { tag: "div", bg: "rgb(255, 255, 255)", children: [{ tag: "input", id: "planted-field", border: "rgb(238, 238, 238)", type: "text" }] }];
  assert.strictEqual(probeIn(makeDom(withField), blind).lowBorder.length, 0);
  assert.strictEqual(probeIn(makeDom(withField)).lowBorder.length, 1);
});

test("contrastChecks: a low text, a low border, a probe that examined nothing and an unnamed control each fail their own check", () => {
  const ok = { theme: "light", overflow: false, unnamed: 0, raw: 0, low: [], lowCount: 0, lowBorder: [], examinedText: 40, examinedFields: 3 };
  const names = (p) => S.contrastChecks(p, "light", "", "t-chat").filter(([, o]) => !o).map(([n]) => n.replace(/^.*: /, ""));
  assert.deepStrictEqual(names(ok), []);
  assert.strictEqual(names({ ...ok, lowCount: 1, low: ["x 2.00 \"y\""] }).length, 1);
  assert.strictEqual(names({ ...ok, lowBorder: ["f 1.20"] }).length, 1);
  assert.strictEqual(names({ ...ok, examinedText: 0 }).length, 1, "a page that rendered nothing must not pass by default");
  assert.strictEqual(names({ ...ok, unnamed: 2 }).length, 1);
  assert.strictEqual(names({ ...ok, overflow: true }).length, 1);
});

// ------------------------------------------------------------------ the leak checks of the report suite
const P = S.planted();
function goodFields() {
  const log = "Error: boom";
  const f = {
    system: "System: Linux\nRAM: 8 GB\nBuriti version: 0.3.0\nEngine: Do not know\nProcessor: Automatic\nModel: \nArchitecture: x86_64",
    error: "Error: boom", stack: "", events: "", rel: "noopener noreferrer", target: "_blank", dis: null, title: "Problem 1a2b3c4d", dtitle: "Problem 1a2b3c4d",
    search: "https://example.invalid/o/r/issues?q=1a2b3c4d",
  };
  f.href = "https://example.invalid/o/r/issues/new?" + new URLSearchParams({ template: "problem.yml", title: f.dtitle, log, system: "Linux", ram: "8 GB", version: "0.3.0" });
  return f;
}
const ctx = (extra = []) => ({ os: "Linux", needles: [["session token", "tok3n-aaaaaaaa"], ["planted user folder (unix)", "jane-planted"], ["planted e-mail", "example.com".replace("example.com", "planted-mail.test")], ...extra] });
const bad = (f, c = ctx()) => S.reportDialogChecks(f, c).filter(([, ok]) => !ok).map(([n]) => n);

test("report dialog checks: clean fields pass every check", () => {
  assert.deepStrictEqual(bad(goodFields()), []);
});

test("report dialog checks, TEETH: a token in the dialog, a path in the link, a bad rel, a wrong log, a wrong system and a disabled link are each caught", () => {
  const f = goodFields();
  assert.deepStrictEqual(bad({ ...f, error: f.error + " tok3n-aaaaaaaa" }), ["dialog and link carry no session token", "the log field of the link equals the dialog text"]);
  const leak = { ...f, href: f.href + "&x=" + encodeURIComponent(P.pathUnix) };
  assert.deepStrictEqual(bad(leak), ["dialog and link carry no planted user folder (unix)"]);
  assert.deepStrictEqual(bad({ ...f, rel: "noopener" }), ["the open link has target _blank, noopener noreferrer, and is enabled"]);
  assert.deepStrictEqual(bad({ ...f, dis: "true" }), ["the open link has target _blank, noopener noreferrer, and is enabled"]);
  assert.deepStrictEqual(bad({ ...f, system: f.system.replace("Linux", "Windows") }), ["the system block names Linux and the version", "the system fields of the link decode"].filter((n, i) => i === 0));
  assert.ok(bad({ ...f, href: "not a url" }).includes("the link is a valid address"));
  assert.deepStrictEqual(bad({ ...f, search: "https://example.invalid/o/r/issues" }), ["the search link uses the fingerprint"]);
});

test("planted values are made up and are not written whole in the source file", () => {
  const src = require("fs").readFileSync(require.resolve("./browser-suites.js"), "utf8");
  assert.ok(!src.includes(P.mail) && !src.includes(P.pathUnix) && !src.includes(P.pathWin));
  assert.ok(/@example\.com$/.test(P.mail) && P.pathUnix.includes("jane-planted"));
});

// ------------------------------------------------------------------ a scripted fake page behind the backend interface
const OS = S.OS_NAME[process.platform] || "Other"; // the suite expects the system name of the machine it runs on
class FakePage {
  constructor(bugs = {}, name = "chrome") {
    this.name = name; this.bugs = bugs; this.keys = []; this.lang = "en"; this.theme = "light"; this.sel = "gguf"; this.focus = ""; this.dlg = null;
    this.planted = false; this.bar = false; this.events = []; this.ann = []; this.what = ""; this.stackOn = true; this.cb = { api: 0, exec: 0 };
    this.caps = { console_errors: name === "chrome" };
    if (name === "chrome") this.offline = async () => {};
  }
  async nav() {} async reload() {} async viewport() {}
  get rtl() { return this.lang === "ar" && !this.bugs.noMirror; }
  async key(k) {
    this.keys.push(k);
    if (this.dlg) { if (k === "Escape") { this.dlg = null; this.focus = this.bugs.focusLost ? "" : "attach-btn"; } return; }
    const tabs = ["gguf", "mlx", "st", "img", "vid", "aud"]; // the last sub-tab of Models is audio generation (0.9.0; video generation was last in 0.8.7, image generation in 0.8.0)
    const i = tabs.indexOf(this.sel);
    const dir = { ArrowRight: this.rtl ? -1 : 1, ArrowLeft: this.rtl ? 1 : -1 }[k];
    if (dir) { this.sel = tabs[Math.max(0, Math.min(5, i + dir))]; this.focus = "mt-" + this.sel; }
    if (k === "End") { this.sel = "aud"; this.focus = "mt-aud"; }
    if (k === "Home") { this.sel = "gguf"; this.focus = "mt-gguf"; }
  }
  probe() {
    const lows = this.bugs.lowText ? ["hint 2.10 \"x\""] : [];
    const p = { theme: this.theme, overflow: false, unnamed: 0, raw: 0, low: lows, lowCount: lows.length, lowBorder: this.bugs.lowBorder ? ["f 1.20"] : [], examinedText: 60, examinedFields: 6 };
    if (this.planted && !this.bugs.blindProbe) { p.low = [...p.low, "planted-text 1.67 \"x\""]; p.lowCount++; p.lowBorder = [...p.lowBorder, "planted-field 1.16"]; }
    return p;
  }
  href() {
    const f = this.fields();
    const log = (f.error.trim() + (this.stackOn && f.stack.trim() ? "\n\nStack:\n" + f.stack.trim() : "") + (f.events.trim() ? "\n\nRecent events:\n" + f.events.trim() : "")).trim();
    const q = new URLSearchParams({ template: "problem.yml", title: "Problem 1a2b3c4d", log, system: OS, ram: "8 GB", version: "0.3.0" });
    if (this.what) q.set("what", this.what);
    if (this.bugs.leakToken) q.set("x", "" + this.secret + "");
    return "https://example.invalid/o/r/issues/new?" + q;
  }
  fields() {
    return {
      system: "System: " + (this.bugs.wrongOs ? "Other" : OS) + "\nRAM: 8 GB\nBuriti version: 0.3.0\nArchitecture: x86_64",
      error: "Error: boom with <secret> in ~/app.js and <email>", stack: "at x (app.js:1)", events: "[1s ago] code err_fit_no_model", href: "", dis: null, rel: this.bugs.badRel ? "" : "noopener noreferrer", target: "_blank",
      title: "Problem 1a2b3c4d", dtitle: "Problem 1a2b3c4d", search: "https://example.invalid/o/r/issues?q=1a2b3c4d",
    };
  }
  async ev(x) {
    let m;
    if ((m = /localStorage\.setItem\('buriti-lang', "(\w+)"\)/.exec(x)) || (m = /localStorage\.setItem\('buriti-lang', '(\w+)'\)/.exec(x))) { this.lang = m[1]; const t = /buriti-theme', "(\w+)"/.exec(x); if (t) this.theme = t[1]; this.sel = "gguf"; this.bar = false; this.events = []; return 1; }
    if ((m = /^\(document\.getElementById\('([\w-]+)'\)\.click\(\), 1\)$/.exec(x))) { if (m[1] === "theme") this.theme = "dark"; if (m[1] === "rp-bar-open") this.dlg = "rpdlg"; if (m[1] === "rp-copy") { if (this.bugs.copyBrokenAll) return 1; this.cb.api++; this.cbText = this.bugs.copyLeaks ? "" + this.secret + "" : "Error: boom"; } return 1; }
    if ((m = /^\(document\.getElementById\('([\w-]+)'\)\.focus\(\), 1\)$/.exec(x))) { this.focus = m[1]; return 1; }
    if (/#mlx-tablist \[role=tab\]/.test(x) && /t\.length-1/.test(x)) return "mt-aud"; // the id of the last sub-tab, read from the page
    if (x === "(document.activeElement && document.activeElement.id) || ''") return this.focus;
    if (/getElementById\('mt-mlx'\)\.getAttribute\('aria-selected'\)/.test(x)) return this.sel === "mlx" ? "true" : "false";
    if (/getElementById\('mt-st'\)\.getAttribute\('aria-selected'\)/.test(x)) return this.sel === "st" ? "true" : "false";
    if (/getElementById\('mp-st'\)\.hidden && document\.getElementById\('mp-mlx'\)\.hidden/.test(x)) return this.sel === "st";
    if (/getElementById\('mt-gguf'\)\.getAttribute\('aria-selected'\)/.test(x)) return this.sel === "gguf" ? "true" : "false";
    if (/getElementById\('mt-gguf'\)\.tabIndex/.test(x)) return this.bugs.tabbableInactive ? 0 : this.sel === "gguf" ? 0 : -1;
    if (/getElementById\('mp-gguf'\)\.hidden/.test(x)) return this.sel === "gguf";
    if (/showModelInfo\(\)/.test(x)) { this.dlg = "modelinfo"; return 1; }
    if (/openQuant\(/.test(x)) { this.dlg = "qzdlg"; return 1; }
    if ((m = /^!document\.getElementById\('(modelinfo|qzdlg)'\)\.open$/.exec(x))) return this.dlg !== m[1];
    if ((m = /getElementById\('(modelinfo|qzdlg)'\)\.open$/.exec(x))) return this.dlg === m[1];
    if ((m = /document\.activeElement\.closest\('#(\w+)'\)$/.exec(x))) return this.dlg === m[1];
    if (/const e = document\.activeElement; return !e \|\| e === document\.body/.test(x)) return !this.bugs.leakFocus;
    if (x === "document.documentElement.getAttribute('data-theme') || ''") return this.theme === "dark" && !this.bugs.noDark ? "dark" : "";
    if (x === S.PROBE_CONTRAST) return this.probe();
    if (x === S.PLANT) { this.planted = true; return 1; }
    // ---- the report suite
    if (x === "typeof window.__buritiReport === 'object'") return true;
    if (x === "document.getElementById('rp-bar').hidden === true") return !this.bar;
    if (x === "document.getElementById('rp-bar').hidden === false") return this.bar;
    if (/MutationObserver/.test(x)) return 1;
    if (x === "document.activeElement && (document.activeElement.id || document.activeElement.tagName)") return this.bugs.stealsFocus && this.bar ? "rp-bar-open" : "BODY";
    if (/throw new Error\(/.test(x)) { if (!this.bugs.noBar) { this.bar = true; this.ann.push("a"); if (this.bugs.twoAnnouncements) this.ann.push("b"); } return 1; }
    if (/fetch\('\/api\/fit'/.test(x)) { if (!this.bugs.noCodedEvent) this.events.push("code:err_fit_no_model"); return 1; }
    if (/fetch\('\/api\/settings'/.test(x) || /method: 'GET', body: 'x'/.test(x)) { if (!this.bugs.noNetworkEvent) this.events.push("network:"); return 1; }
    if (/events\(\)\.map/.test(x)) return this.events;
    if (x === "window.__ann.filter(Boolean)") return this.ann;
    if (x === "document.getElementById('rpdlg').open === true") return this.dlg === "rpdlg";
    if (/system: g\('rp-system'\)/.test(x)) { const f = this.fields(); f.href = this.href(); if (this.bugs.leakDialog) f.error += " " + this.secret + ""; return f; }
    if (/getElementById\('rp-what'\)/.test(x) && /dispatchEvent/.test(x)) { this.what = JSON.parse(/w\.value = (".*?");/.exec(x)[1]); this.stackOn = false; return 1; }
    if (x === "document.getElementById('rp-open').href") return this.href();
    if (/rpdlg\[aria-labelledby=rp-title\]/.test(x)) return true;
    if (/window\.__cb = \{/.test(x)) return 1;
    if (/api: window\.__cb\.api/.test(x)) return { api: this.cb.api, exec: this.cb.exec, noapi: false, text: this.cbText || "", note: this.bugs.copyBrokenAll ? "" : "Copied", secure: true };
    if (/rp-events/.test(x) && /repeat\(3000\)/.test(x)) { this.big = true; return 1; }
    if (/rp-long'\)\.hidden/.test(x)) return { len: this.bugs.hugeLink ? 20000 : 6900, hidden: !!this.bugs.hugeLink };
    if (/window\.__lc = 'pending'/.test(x)) return 1;
    if (x === "window.__lc") return "null";
    throw new Error("unscripted expression: " + x.slice(0, 120));
  }
}
async function runSuite(fn, bugs, name) {
  const be = new FakePage(bugs, name);
  be.secret = "tok3n-aaaaaaaa";
  const R = { checks: [] };
  const check = (suite, n, ok, detail, info) => R.checks.push({ suite, name: n, ok: !!ok, detail: detail ? String(detail) : undefined, informational: !!info });
  await fn(be, { url: "http://127.0.0.1:1/#token=x", token: "tok3n-aaaaaaaa", apiKey: "buriti-keykeykey", home: "/tmp/home-xyz" }, R, check);
  return { R, failed: R.checks.filter((c) => !c.ok).map((c) => c.name) };
}

test("a11y suite on a well-behaved fake page: every check passes (arrow keys mirrored, dialogs, both themes, planted proof)", async () => {
  const { R, failed } = await runSuite(S.suiteA11y, {});
  assert.deepStrictEqual(failed, []);
  assert.ok(R.checks.length >= 50, "checks: " + R.checks.length);
  assert.ok(R.a11y.planted.text_seen && R.a11y.planted.border_seen);
  assert.strictEqual(R.a11y.contrast.length, 2 * (S.APP_TABS.length + 1), "every screen + the Safetensors sub-tab, in two themes");
  assert.strictEqual(R.a11y.subtabs.find((s) => s.lang === "ar").next_arrow, "ArrowLeft");
});

test("a11y suite TEETH: each planted bug fails the check that watches for it", async () => {
  const f = async (bugs, name) => (await runSuite(S.suiteA11y, bugs, name)).failed;
  assert.ok((await f({ noMirror: true })).some((n) => /sub-tabs \(ar\): the "next" arrow/.test(n)), "an arrow that is not mirrored in Arabic");
  assert.ok((await f({ tabbableInactive: true })).some((n) => /out of the Tab order/.test(n)));
  assert.ok((await f({ focusLost: true })).some((n) => /focus returns to the control/.test(n)));
  assert.ok((await f({ leakFocus: true })).some((n) => /never reach the page behind/.test(n)));
  assert.ok((await f({ lowText: true })).some((n) => /text contrast/.test(n)));
  assert.ok((await f({ lowBorder: true })).some((n) => /field borders/.test(n)));
  assert.ok((await f({ noDark: true })).some((n) => /dark theme is applied/.test(n)));
  const blind = await f({ blindProbe: true });
  assert.deepStrictEqual(blind.filter((n) => n.startsWith("teeth:")).length, 2, "a probe that sees nothing fails both proofs");
});

test("a11y suite in Safari: key- and focus-driven checks are marked informational, page-state checks are not", async () => {
  const { R } = await runSuite(S.suiteA11y, { focusLost: true, lowText: true }, "safari");
  const focus = R.checks.find((c) => /focus returns to the control/.test(c.name));
  assert.ok(!focus.ok && focus.informational && /informational for Safari/.test(focus.name));
  const contrast = R.checks.find((c) => /text contrast/.test(c.name) && !c.ok);
  assert.ok(contrast && !contrast.informational, "a contrast failure in Safari is a real finding");
});

test("report suite on a well-behaved fake page: every check passes", async () => {
  const { R, failed } = await runSuite(S.suiteReport, {});
  assert.deepStrictEqual(failed, []);
  assert.ok(R.checks.length >= 25, "checks: " + R.checks.length);
  assert.strictEqual(R.report.facts.network_failure, "real offline switch (DevTools protocol)");
  assert.ok(R.report.facts.clipboard.clipboard_api_calls >= 1);
  assert.ok(!JSON.stringify(R).includes("tok3n-aaaaaaaa"), "the token is not in the result");
});

test("report suite in a WebDriver browser records how the network failure was emulated", async () => {
  const { R, failed } = await runSuite(S.suiteReport, {}, "firefox");
  assert.deepStrictEqual(failed, []);
  assert.ok(/emulated/.test(R.report.facts.network_failure));
});

test("report suite TEETH: each planted bug fails the check that watches for it", async () => {
  const f = async (bugs) => (await runSuite(S.suiteReport, bugs)).failed;
  assert.ok((await f({ noBar: true })).some((n) => /bar is shown/.test(n)));
  assert.ok((await f({ stealsFocus: true })).some((n) => /does not take the focus/.test(n)));
  assert.ok((await f({ twoAnnouncements: true })).some((n) => /one announcement/.test(n)));
  assert.ok((await f({ noCodedEvent: true })).some((n) => /coded error/.test(n)));
  assert.ok((await f({ noNetworkEvent: true })).some((n) => /network failure/.test(n)));
  assert.ok((await f({ leakDialog: true })).some((n) => /carry no session token/.test(n)));
  assert.ok((await f({ leakToken: true })).some((n) => /carry no session token/.test(n)));
  assert.ok((await f({ badRel: true })).some((n) => /target _blank/.test(n)));
  assert.ok((await f({ wrongOs: true })).some((n) => /system block/.test(n)));
  assert.ok((await f({ copyLeaks: true })).some((n) => /copies carries no secret/.test(n)));
  assert.ok((await f({ copyBrokenAll: true })).some((n) => /copy button takes a copy path/.test(n)));
  assert.ok((await f({ hugeLink: true })).some((n) => /stays at 7000/.test(n)));
});

test("the expected system name follows the platform the suite runs on", () => {
  assert.strictEqual(S.OS_NAME.linux, "Linux");
  assert.strictEqual(S.OS_NAME.darwin, "macOS");
  assert.strictEqual(S.OS_NAME.win32, "Windows");
  void os;
});

test("backend keys: arrows, Home and End exist for Chrome (virtual key codes) and WebDriver (private-use code points)", () => {
  for (const k of ["ArrowLeft", "ArrowRight", "Home", "End", "Tab", "Enter", "Escape"]) assert.ok(B.VK[k] > 0, "vk " + k);
  for (const k of ["ArrowLeft", "ArrowRight", "Home", "End"]) assert.ok(B.KEYS[k].charCodeAt(0) >= 0xe000, "webdriver " + k);
  assert.deepStrictEqual(["ArrowLeft", "ArrowRight", "Home", "End"].map((k) => B.KEYS[k].charCodeAt(0).toString(16)), ["e012", "e014", "e011", "e010"]);
  assert.deepStrictEqual(["ArrowLeft", "ArrowRight", "Home", "End"].map((k) => B.VK[k]), [37, 39, 36, 35]);
});
