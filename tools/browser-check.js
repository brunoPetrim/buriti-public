// Browser checks for CI (D158): layout, right-to-left, accessible names, raw translation keys, keyboard walk and dialog focus, in a real
// browser. Own script, no npm packages, no downloads: the ONLY things it starts are (1) the browser or the WebDriver server that is
// PRE-INSTALLED on the GitHub-hosted runner image, (2) the program's own freshly built executable on 127.0.0.1, and (3) it opens
// the repository's own static site as file:// pages. Manual workflow only (.github/workflows/validate-browsers.yml).
//
//   node tools/browser-check.js --browser chrome|firefox|safari [--suites ui,kbd,site,a11y,report] [--langs en,ar,ur,ja,th,de] [--out ci-out]
//
// Backends: Chrome through the DevTools protocol (real key events with Input.dispatchKeyEvent); Firefox and Safari through the
// WebDriver classic HTTP API (geckodriver / safaridriver, both preinstalled; keys through the Actions API).
// Environment (all optional; the known locations of the runner images are the defaults):
//   BURITI_BIN         the program's executable (default target/debug/buriti)
//   BURITI_CHROME      Chrome executable;   BURITI_GECKODRIVER  geckodriver (default $GECKOWEBDRIVER/geckodriver or PATH)
//   BURITI_SAFARIDRIVER safaridriver (default /usr/bin/safaridriver)
// Output: <out>/browser-<browser>.json (results, layout rows, what could not be done, screenshot list with sha256) and the
// screenshots in <out>/shots. tools/ci-report.js reads the JSON and prints it inside the checksummed report block.
// Everything it cannot do is written to `could_not` with the reason; nothing is guessed.
"use strict";
const { spawn } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const net = require("net");
const http = require("http");
const crypto = require("crypto");
const { expandList, langsOfInterface } = require("./ci-list.js");
const { suiteA11y, suiteReport, APP_TABS, shownJs } = require("./browser-suites.js"); // D159: the accessibility and the "report a problem" suites

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const freePort = () => new Promise((res, rej) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });
const exists = (p) => { try { return fs.statSync(p).isFile(); } catch (_) { return false; } };
const which = (name) => { for (const d of (process.env.PATH || "").split(path.delimiter)) { const p = path.join(d, name + (process.platform === "win32" ? ".exe" : "")); if (exists(p)) return p; } return null; };

// ---------------------------------------------------------------- minimal WebSocket client (text frames), for the DevTools protocol
function wsConnect(url) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const key = crypto.randomBytes(16).toString("base64");
    const req = http.request({ host: u.hostname, port: u.port, path: u.pathname + u.search, headers: { Connection: "Upgrade", Upgrade: "websocket", "Sec-WebSocket-Key": key, "Sec-WebSocket-Version": "13" } });
    req.on("upgrade", (res, socket, head) => {
      let buf = head && head.length ? Buffer.from(head) : Buffer.alloc(0);
      let frag = [];
      const api = { onmessage: null };
      const parse = () => {
        for (;;) {
          if (buf.length < 2) return;
          const b0 = buf[0];
          let len = buf[1] & 0x7f, off = 2;
          if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); off = 4; }
          else if (len === 127) { if (buf.length < 10) return; len = Number(buf.readBigUInt64BE(2)); off = 10; }
          if (buf.length < off + len) return;
          const payload = buf.subarray(off, off + len);
          buf = buf.subarray(off + len);
          const op = b0 & 0x0f;
          if (op === 8) { socket.end(); return; }
          if (op === 1 || op === 2 || op === 0) {
            frag.push(payload);
            if (b0 & 0x80) { const msg = Buffer.concat(frag).toString("utf8"); frag = []; if (api.onmessage) api.onmessage(msg); }
          }
        }
      };
      socket.on("data", (d) => { buf = Buffer.concat([buf, d]); parse(); });
      socket.on("error", () => {});
      api.send = (s) => {
        const p = Buffer.from(s, "utf8"), mask = crypto.randomBytes(4);
        let h;
        if (p.length < 126) h = Buffer.from([0x81, 0x80 | p.length]);
        else if (p.length < 65536) { h = Buffer.alloc(4); h[0] = 0x81; h[1] = 0x80 | 126; h.writeUInt16BE(p.length, 2); }
        else { h = Buffer.alloc(10); h[0] = 0x81; h[1] = 0x80 | 127; h.writeBigUInt64BE(BigInt(p.length), 2); }
        const m = Buffer.alloc(p.length);
        for (let i = 0; i < p.length; i++) m[i] = p[i] ^ mask[i & 3];
        socket.write(Buffer.concat([h, mask, m]));
      };
      api.close = () => socket.destroy();
      resolve(api);
    });
    req.on("error", reject);
    req.end();
  });
}

// ---------------------------------------------------------------- backends: same small interface
const KEYS = { Tab: String.fromCharCode(0xe004), Enter: String.fromCharCode(0xe007), Return: String.fromCharCode(0xe006), Escape: String.fromCharCode(0xe00c), Shift: String.fromCharCode(0xe008), End: String.fromCharCode(0xe010), Home: String.fromCharCode(0xe011), ArrowLeft: String.fromCharCode(0xe012), ArrowRight: String.fromCharCode(0xe014) };
const VK = { Tab: 9, Enter: 13, Escape: 27, End: 35, Home: 36, ArrowLeft: 37, ArrowRight: 39 };

class Chrome {
  constructor(exe) { this.exe = exe; this.name = "chrome"; this.id = 0; this.pend = new Map(); }
  async start() {
    this.dir = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-chrome-"));
    const port = await freePort();
    const args = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", `--remote-debugging-port=${port}`, `--user-data-dir=${this.dir}`, "--window-size=1280,900"];
    // Ubuntu 24.04 restricts the unprivileged user namespaces Chrome's sandbox needs; this Chrome only ever opens our own local pages
    if (process.platform === "linux") args.push("--no-sandbox");
    args.push("about:blank");
    this.proc = spawn(this.exe, args, { stdio: "ignore" });
    for (let i = 0; i < 100 && !this.ws; i++) {
      try {
        const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
        const pg = list.find((x) => x.type === "page");
        if (pg) this.ws = await wsConnect(pg.webSocketDebuggerUrl);
      } catch (_) { await sleep(300); }
    }
    if (!this.ws) throw new Error("Chrome did not answer on the DevTools port");
    this.errors = [];
    this.ws.onmessage = (t) => {
      const d = JSON.parse(t);
      if (d.id && this.pend.has(d.id)) { this.pend.get(d.id)(d); this.pend.delete(d.id); return; }
      if (d.method === "Runtime.exceptionThrown") this.errors.push("exception: " + String((d.params.exceptionDetails.exception && d.params.exceptionDetails.exception.description) || d.params.exceptionDetails.text).slice(0, 160));
      if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") this.errors.push("console.error: " + d.params.args.map((a) => a.value || a.description || "").join(" ").slice(0, 160));
      if (d.method === "Network.loadingFailed") this.errors.push("request failed: " + (d.params.errorText || ""));
    };
    await this.send("Page.enable"); await this.send("Runtime.enable"); await this.send("Network.enable");
    const v = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    this.version = v.Browser || "";
    this.caps = { console_errors: true, full_page_screenshot: true, real_key_events: true };
  }
  send(method, params = {}) { return new Promise((r) => { const i = ++this.id; this.pend.set(i, r); this.ws.send(JSON.stringify({ id: i, method, params })); }); }
  async ev(expr) {
    const r = await this.send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
    if (r.error) throw new Error(JSON.stringify(r.error).slice(0, 300));
    if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 300));
    return r.result.result.value;
  }
  async nav(url) { this.errors = []; await this.send("Page.navigate", { url }); await sleep(1500); }
  async reload() { await this.send("Page.reload", { ignoreCache: true }); await sleep(3000); }
  async viewport(w, h, mobile) { await this.send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: !!mobile }); }
  async key(name, shift) {
    const vk = VK[name];
    const base = { key: name, code: name, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, modifiers: shift ? 8 : 0 };
    await this.send("Input.dispatchKeyEvent", name === "Enter" ? { type: "keyDown", text: "\r", unmodifiedText: "\r", ...base } : { type: "rawKeyDown", ...base });
    await this.send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
  }
  // a real offline switch (the report suite uses it); WebDriver classic has none
  async offline(on) { await this.send("Network.emulateNetworkConditions", { offline: !!on, latency: 0, downloadThroughput: on ? 0 : -1, uploadThroughput: on ? 0 : -1 }); }
  async focusWindow() { return true; } // Chrome headless always has focus for key events
  async shot(full) { const s = await this.send("Page.captureScreenshot", { format: "png", captureBeyondViewport: !!full }); return Buffer.from(s.result.data, "base64"); }
  async close() { try { this.ws && this.ws.close(); } catch (_) {} try { this.proc && this.proc.kill(); } catch (_) {} try { fs.rmSync(this.dir, { recursive: true, force: true }); } catch (_) {} }
}

class WebDriver {
  constructor(name, driverExe, caps) { this.name = name; this.driverExe = driverExe; this.capsReq = caps; }
  async http(method, p, body) {
    const r = await fetch(`http://127.0.0.1:${this.port}${p}`, { method, headers: { "content-type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
    const t = await r.text();
    let j; try { j = JSON.parse(t); } catch (_) { j = { value: t }; }
    // a WebDriver error is a non-2xx answer (or, defensively, an object with the three fields of the spec); a VALUE that a page script returns and
    // that happens to have an `error` field (the report suite does) is not an error (Safari stopped the whole report suite on it)
    const specError = j.value && typeof j.value === "object" && typeof j.value.error === "string" && typeof j.value.message === "string" && typeof j.value.stacktrace === "string";
    if (!r.ok || specError) throw new Error(`${method} ${p}: ${(j.value && (j.value.message || j.value.error)) || r.status}`.slice(0, 300));
    return j.value;
  }
  async start() {
    this.port = await freePort();
    this.proc = spawn(this.driverExe, this.name === "safari" ? ["-p", String(this.port)] : ["--port", String(this.port), "--host", "127.0.0.1"], { stdio: "ignore" });
    for (let i = 0; i < 60; i++) { try { await fetch(`http://127.0.0.1:${this.port}/status`); break; } catch (_) { await sleep(300); } }
    const s = await this.http("POST", "/session", { capabilities: { alwaysMatch: this.capsReq } });
    this.sid = s.sessionId;
    this.version = [s.capabilities.browserName, s.capabilities.browserVersion].filter(Boolean).join(" ");
    this.errors = [];
    this.caps = { console_errors: false, full_page_screenshot: false, real_key_events: true };
  }
  S(p) { return `/session/${this.sid}${p}`; }
  async ev(expr) {
    if (this.name !== "firefox") return this.http("POST", this.S("/execute/sync"), { script: "return " + expr, args: [] });
    // geckodriver runs a script in a sandbox: it cannot see the page's top-level `let`/`const` (TOKEN, SETTINGS), the properties the page
    // added to `window` (window.__ann, window.__cb) are hidden behind a wrapper, and an error thrown from a timer never reaches the page's
    // own handlers. So the expression runs in the PAGE (an injected script element) and its JSON result comes back through an attribute.
    const wrapped = `(() => {
      const id = 'bev' + Math.random().toString(36).slice(2);
      const s = document.createElement('script');
      s.textContent = 'try { document.documentElement.setAttribute("' + id + '", JSON.stringify({ v: (' + ${JSON.stringify(expr)} + '\\n) })); } catch (e) { document.documentElement.setAttribute("' + id + '", JSON.stringify({ e: String((e && e.message) || e) })); }';
      document.documentElement.appendChild(s); s.remove();
      const out = document.documentElement.getAttribute(id); document.documentElement.removeAttribute(id); return out; })()`;
    const raw = await this.http("POST", this.S("/execute/sync"), { script: "return " + wrapped, args: [] });
    if (raw === null || raw === undefined) return undefined;
    if (typeof raw !== "string") return raw;
    const r = JSON.parse(raw);
    if (r.e !== undefined) throw new Error("page script: " + r.e);
    return r.v;
  }
  async nav(url) { await this.http("POST", this.S("/url"), { url }); await sleep(1500); }
  async reload() { await this.http("POST", this.S("/refresh"), {}); await sleep(3000); }
  async viewport(w, h) { try { await this.http("POST", this.S("/window/rect"), { width: w, height: h + 100 }); } catch (_) {} }
  async key(name, shift) {
    const acts = [];
    if (shift) acts.push({ type: "keyDown", value: KEYS.Shift });
    acts.push({ type: "keyDown", value: KEYS[name] }, { type: "keyUp", value: KEYS[name] });
    if (shift) acts.push({ type: "keyUp", value: KEYS.Shift });
    await this.http("POST", this.S("/actions"), { actions: [{ type: "key", id: "kbd", actions: acts }] });
    await this.http("DELETE", this.S("/actions"));
  }
  // Gives the page OS-level focus the way a person would: re-select the window, then a REAL pointer click (not element.click()) on an empty corner of
  // the page. A headless Firefox that never got a click keeps document.hasFocus() false and then ignores Tab and Enter (the 9 failures of the CI runs
  // of 2026-12-21 and 2026-12-23). Returns document.hasFocus() afterwards.
  async focusWindow() {
    try { const h = await this.http("GET", this.S("/window")); await this.http("POST", this.S("/window"), { handle: h }); } catch (_) {}
    try {
      await this.http("POST", this.S("/actions"), { actions: [{ type: "pointer", id: "mouse", parameters: { pointerType: "mouse" }, actions: [
        { type: "pointerMove", duration: 0, origin: "viewport", x: 2, y: 2 }, { type: "pointerDown", button: 0 }, { type: "pointerUp", button: 0 }] }] });
      await this.http("DELETE", this.S("/actions"));
    } catch (_) {}
    await sleep(300);
    try { return !!(await this.ev("document.hasFocus()")); } catch (_) { return false; }
  }
  async shot() { return Buffer.from(await this.http("GET", this.S("/screenshot")), "base64"); }
  async close() {
    try { this.sid && (await this.http("DELETE", this.S(""))); } catch (_) {}
    try { this.proc && this.proc.kill(); } catch (_) {}
  }
}

function makeBackend(browser, could) {
  if (browser === "chrome") {
    const cands = [process.env.BURITI_CHROME, "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", which("google-chrome"), which("chromium")].filter(Boolean);
    const exe = cands.find(exists);
    if (!exe) { could.push("Chrome: no executable found in the known places of the runner images (set BURITI_CHROME)."); return null; }
    return new Chrome(exe);
  }
  if (browser === "firefox") {
    const cands = [process.env.BURITI_GECKODRIVER, process.env.GECKOWEBDRIVER && path.join(process.env.GECKOWEBDRIVER, "geckodriver"), "/usr/local/share/gecko_driver/geckodriver", "/opt/homebrew/bin/geckodriver", "/usr/local/bin/geckodriver", which("geckodriver")].filter(Boolean);
    const exe = cands.find(exists);
    if (!exe) { could.push("Firefox: no geckodriver found in the known places of the runner images (set BURITI_GECKODRIVER)."); return null; }
    return new WebDriver("firefox", exe, { browserName: "firefox", "moz:firefoxOptions": { args: ["-headless"], prefs: { "focusmanager.testmode": true } } });
  }
  if (browser === "safari") {
    const exe = [process.env.BURITI_SAFARIDRIVER, "/usr/bin/safaridriver"].filter(Boolean).find(exists);
    if (process.platform !== "darwin" || !exe) { could.push("Safari: only on macOS with /usr/bin/safaridriver."); return null; }
    return new WebDriver("safari", exe, { browserName: "safari" });
  }
  could.push("unknown browser " + browser);
  return null;
}

// ---------------------------------------------------------------- the program under test
async function startApp(could) {
  const exe = process.env.BURITI_BIN || path.join("target", "debug", process.platform === "win32" ? "buriti.exe" : "buriti");
  if (!exists(exe)) { could.push(`the program executable ${exe} does not exist (build it first)`); return null; }
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-browser-home-"));
  const port = await freePort();
  const proc = spawn(exe, [], { env: { ...process.env, BURITI_HOME: home, BURITI_PORT: String(port), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin") } });
  let out = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (out += d));
  let m = null;
  for (let i = 0; i < 150 && !m; i++) { m = out.match(/http:\/\/127\.0\.0\.1:(\d+)\/#token=([0-9a-f]+)/); if (!m) await sleep(200); }
  if (!m) { could.push("the program printed no URL with a token: " + out.slice(0, 200).replace(/\s+/g, " ")); proc.kill(); return null; }
  let apiKey = "";
  try { apiKey = fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim(); } catch (_) {}
  return { url: m[0], token: m[2], home, apiKey, stop: () => { try { proc.kill(); } catch (_) {} try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} } };
}

// ---------------------------------------------------------------- in-page probes (browser independent)
const PROBE_UI = `(() => {
  const de = document.documentElement;
  const over = de.scrollWidth > de.clientWidth + 1;
  const vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && e.offsetParent !== null; };
  const wide = [...document.querySelectorAll('body *')].filter((e) => vis(e) && e.getBoundingClientRect().right > de.clientWidth + 2 && getComputedStyle(e).position !== 'fixed').slice(0, 5).map((e) => (e.id || e.tagName) + ':' + Math.round(e.getBoundingClientRect().right));
  const foc = [...document.querySelectorAll('button, a[href], input, select, textarea, [tabindex]:not([tabindex="-1"])')].filter(vis);
  const name = (e) => (e.getAttribute('aria-label') || (e.labels && e.labels[0] && e.labels[0].textContent) || (e.getAttribute('aria-labelledby') && (document.getElementById(e.getAttribute('aria-labelledby')) || {}).textContent) || e.textContent || e.getAttribute('title') || e.getAttribute('placeholder') || '').trim();
  const noName = foc.filter((e) => !name(e)).slice(0, 8).map((e) => (e.tagName + '#' + (e.id || '')).slice(0, 60));
  const raw = [...document.querySelectorAll('[data-i18n]')].filter(vis).filter((e) => /^[a-z]+_[a-z0-9_]+$/.test(e.textContent.trim())).slice(0, 5).map((e) => e.textContent.trim());
  return { dir: de.dir, lang: de.lang, innerWidth: innerWidth, over, wide, focusable: foc.length, noName, raw };
})()`;
const PROBE_SITE = `(() => {
  const de = document.documentElement;
  const over = de.scrollWidth > de.clientWidth + 1;
  const inScroll = (e) => { for (let p = e.parentElement; p; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll') return true; } return false; };
  const wide = [...document.querySelectorAll('body *')].filter((e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.right > de.clientWidth + 2 && s.position !== 'fixed' && s.display !== 'none' && !inScroll(e); }).slice(0, 4).map((e) => (e.id || e.tagName + '.' + String(e.className).slice(0, 20)) + ':' + Math.round(e.getBoundingClientRect().right));
  const broken = [...document.images].filter((i) => i.complete && i.naturalWidth === 0).map((i) => i.getAttribute('src')).slice(0, 3);
  const raw = [...document.querySelectorAll('[data-i18n]')].filter((e) => e.offsetParent !== null && /^[0-9a-f]{8}$/.test(e.textContent.trim())).length;
  return { htmlLang: de.lang, dir: de.dir, innerWidth: innerWidth, over, wide, broken, raw };
})()`;
const PROBE_STOP = `(() => {
  const e = document.activeElement; if (!e || e === document.body) return { body: true };
  const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
  const name = (e.getAttribute('aria-label') || (e.labels && e.labels[0] && e.labels[0].textContent) || (e.getAttribute('aria-labelledby') && (document.getElementById(e.getAttribute('aria-labelledby')) || {}).textContent) || e.textContent || e.getAttribute('title') || e.getAttribute('placeholder') || '').trim().slice(0, 40);
  const ring = (cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0) || (cs.boxShadow && cs.boxShadow !== 'none');
  const visible = r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none';
  let fv = null; try { fv = e.matches(':focus-visible'); } catch (x) {}
  return { id: e.id || '', tag: e.tagName, name, ring: !!ring, visible, tabindex: e.getAttribute('tabindex'), why: 'focus-visible=' + fv + ' hasFocus=' + document.hasFocus() + ' outline=' + cs.outlineStyle + '/' + cs.outlineWidth + ' shadow=' + (cs.boxShadow && cs.boxShadow !== 'none' ? 'yes' : 'none') };
})()`;

// ---------------------------------------------------------------- the suites
// `all` (any case, alone or in the list) = every suite / every interface language of web/i18n.js (tools/ci-list.js); other names are kept as given
const ALL_SUITES = ["ui", "kbd", "site", "a11y", "report"];
const resolveSuites = (raw) => expandList(raw, { all: ALL_SUITES, re: /,/ }).items;
const resolveLangs = (raw) => expandList(raw, { all: langsOfInterface(), re: /,/ }).items;
async function main() {
  const browser = arg("browser", "chrome");
  const suites = resolveSuites(arg("suites", "ui,kbd,site,a11y,report"));
  const langs = resolveLangs(arg("langs", "en,ar,ur,ja,th,de"));
  const outDir = arg("out", process.env.BURITI_CI_OUT || "ci-out");
  const shotDir = path.join(outDir, "shots");
  fs.mkdirSync(shotDir, { recursive: true });
  const R = { schema: "buriti-browser-check/1", browser, platform: process.platform, arch: process.arch, version: null, backend: browser === "chrome" ? "DevTools protocol" : "WebDriver classic (" + (browser === "firefox" ? "geckodriver" : "safaridriver") + ")", capabilities: null, checks: [], layout: [], screenshots: [], could_not: [], notes: [] };
  // info = true marks a check whose result is informational in this browser (for example key-driven checks in Safari), not a verdict
  const check = (suite, name, ok, detail, info) => R.checks.push({ suite, name, ok: !!ok, detail: detail ? String(detail).slice(0, 300) : undefined, ...(info ? { informational: true } : {}) });
  const saveShot = (file, buf) => { fs.writeFileSync(path.join(shotDir, file), buf); R.screenshots.push({ file, bytes: buf.length, sha256: crypto.createHash("sha256").update(buf).digest("hex") }); };
  let be = null, app = null;
  const secretsSeen = [];
  try {
    be = makeBackend(browser, R.could_not);
    if (be) {
      try { await be.start(); R.version = be.version; R.capabilities = be.caps; }
      catch (e) {
        R.could_not.push(`${browser} could not be started: ${e.message}` + (browser === "safari" ? " (safaridriver needs remote automation: run `sudo safaridriver --enable` once; the workflow does it only when the input safari_enable_sudo is ticked)" : ""));
        try { await be.close(); } catch (_) {}
        be = null;
      }
    }
    if (be) {
      if (["ui", "kbd", "a11y", "report"].some((x) => suites.includes(x))) { app = await startApp(R.could_not); if (app) for (const x of [app.token, app.apiKey, app.home]) if (x && String(x).length >= 6) secretsSeen.push(String(x)); }
      if (app && suites.includes("ui")) await suiteUi(be, app, langs, R, check, saveShot);
      if (app && suites.includes("kbd")) await suiteKbd(be, app, langs[0] || "en", R, check);
      if (app && suites.includes("a11y")) await suiteA11y(be, app, R, check);
      if (app && suites.includes("report")) await suiteReport(be, app, R, check);
      if (suites.includes("site")) await suiteSite(be, R, check, saveShot);
    }
  } catch (e) {
    R.could_not.push("unexpected error: " + String(e.stack || e.message).slice(0, 400));
  } finally {
    try { be && (await be.close()); } catch (_) {}
    try { app && app.stop(); } catch (_) {}
  }
  if (browser === "safari") R.notes.push("Safari does not move focus to buttons and links with Tab unless 'Press Tab to highlight each item on a webpage' is on: the keyboard suite results are informational for Safari, not a verdict.");
  if (browser !== "chrome") R.notes.push("Console errors and failed requests are not collected through WebDriver classic; the site suite reports them only for Chrome.");
  R.notes.push("Screenshots are written to the job's ci-out/shots folder and listed here with their SHA-256; they cannot be pasted back. Artifact upload is disabled (see docs/CI.md).");
  R.summary = { passed: R.checks.filter((c) => c.ok).length, failed: R.checks.filter((c) => !c.ok).length, failed_informational: R.checks.filter((c) => !c.ok && c.informational).length, layout_rows: R.layout.length, layout_with_overflow: R.layout.filter((r) => r.over).length };
  // last line of defence: the session token, the API key and the temporary folder never reach the written report
  let text = JSON.stringify(R, null, 1);
  for (const x of secretsSeen) text = text.split(x).join("<redacted>");
  fs.writeFileSync(path.join(outDir, `browser-${browser}.json`), text + "\n");
  console.log(JSON.stringify(R.summary), "could_not:", R.could_not.length);
  for (const c of R.checks) console.log((c.ok ? "PASS " : "FAIL ") + c.suite + ": " + c.name + (c.detail ? "  " + c.detail : ""));
  for (const c of R.could_not) console.log("COULD NOT: " + c);
  process.exit(0);
}

async function suiteUi(be, app, langs, R, check, saveShot) {
  await be.viewport(1280, 900, false);
  for (const lang of langs) {
    await be.nav(app.url);
    await be.ev(`(localStorage.setItem('buriti-lang', ${JSON.stringify(lang)}), 1)`);
    await be.reload();
    for (const tab of APP_TABS) {
      try {
        await be.ev(`(document.getElementById('${tab}').click(), 1)`);
        await sleep(700);
        if (!(await be.ev(shownJs(tab)))) { check("ui", `${lang}/${tab}: the screen opens`, false, "the button did not show its screen"); continue; }
        const info = await be.ev(PROBE_UI);
        R.layout.push({ suite: "ui", lang, tab, ...info });
        const rtl = ["ar", "ur", "he", "fa"].includes(lang);
        check("ui", `${lang}/${tab}: no horizontal overflow, ${rtl ? "dir=rtl" : "dir=ltr"}, no unnamed control, no raw translation key`, !info.over && info.dir === (rtl ? "rtl" : "ltr") && info.noName.length === 0 && info.raw.length === 0,
          JSON.stringify({ over: info.over, wide: info.wide, dir: info.dir, noName: info.noName, raw: info.raw }));
        saveShot(`${be.name}-ui-${lang}-${tab}.png`, await be.shot(true));
      } catch (e) { check("ui", `${lang}/${tab}: probe ran`, false, e.message); }
    }
  }
}

// Polls a page expression until it is true; answers the time it took in ms, or -1. A fixed wait is not enough where the page asks the server first:
// the report dialog makes two requests before it opens, and a loaded CI Mac took longer than the 0.9 s this suite used to wait (run 51855185803).
async function waitTrue(be, expr, maxMs, stepMs = 150) {
  const t0 = Date.now();
  for (;;) {
    if (await be.ev(expr)) return Date.now() - t0;
    if (Date.now() - t0 >= maxMs) return -1;
    await sleep(stepMs);
  }
}

async function suiteKbd(be, app, lang, R, check) {
  await be.viewport(1280, 900, false);
  await be.nav(app.url);
  await be.ev(`(localStorage.setItem('buriti-lang', ${JSON.stringify(lang)}), 1)`);
  await be.reload();
  const info = be.name === "safari" ? " (informational for Safari)" : "";
  // A headless browser that has no OS-level focus (Firefox on the runner) gives key events to nobody: Tab and Enter move nothing and every key
  // check would fail for a reason that is not the page. Say so once, as an informational line, and skip the suite instead of failing it.
  if (be.name !== "chrome") {
    let focused = await be.focusWindow();
    if (!focused) {
      check("kbd", "keyboard suite skipped: the page has no OS focus in this browser (document.hasFocus() is false), so key events would not reach it" + info, true, "run it in a browser with a focused window to get a verdict", true);
      return;
    }
  }
  // the tab buttons are clicked by script, which can take the window focus back: ask for it again before every key phase, and say so when it is lost
  const withFocus = async (label) => {
    if (be.name === "chrome") return true;
    if (await be.focusWindow()) return true;
    check("kbd", label + ": skipped, the page lost the OS focus (document.hasFocus() is false)" + info, true, "harness limit of a headless browser, not a verdict", true);
    return false;
  };
  for (const tabId of APP_TABS) {
    try {
      await be.ev(`(document.getElementById('${tabId}').click(), 1)`);
      await sleep(600);
      if (!(await withFocus("tab walk " + tabId))) continue;
      await be.ev("(document.activeElement && document.activeElement.blur(), window.scrollTo(0, 0), 1)");
      const seen = [], problems = [];
      for (let i = 0; i < 90; i++) {
        await be.key("Tab", false);
        const s = await be.ev(PROBE_STOP);
        if (s.body) { seen.push("(body)"); break; }
        const sig = s.tag + "#" + s.id + ":" + s.name;
        if (seen.includes(sig) && seen[0] === sig) break;
        seen.push(sig);
        if (!s.visible) problems.push("hidden stop " + sig);
        if (!s.name) problems.push("no name " + sig);
        if (!s.ring) problems.push("no focus ring " + sig + " [" + s.why + "]");
        if (s.tabindex && +s.tabindex > 0) problems.push("positive tabindex " + sig);
      }
      check("kbd", `tab walk ${tabId}: ${seen.length} stops, none hidden, unnamed or without a focus ring${info}`, problems.length === 0 && seen.length > 1, problems.slice(0, 6).join(" | "));
    } catch (e) { check("kbd", `tab walk ${tabId}: ran`, false, e.message); }
  }
  const dialogCase = async (label, tabId, openerId, dlgId, opt = {}) => {
    try {
      await be.ev(`(document.getElementById('${tabId}').click(), 1)`);
      await sleep(1800);
      await be.ev(`((document.getElementById('${openerId}') || { scrollIntoView() {} }).scrollIntoView({ block: 'center' }), 1)`);
      if (!(await be.ev(`!!document.getElementById('${openerId}')`))) { check("kbd", label + ": opener exists", false, openerId); return; }
      if (!(await withFocus(label))) return; // before the prep: the click on the corner would close the paperclip menu the prep opens
      if (opt.prep) { await be.ev(opt.prep); await sleep(300); }
      await be.ev(`(document.getElementById('${openerId}').focus(), 1)`);
      const before = await be.ev(`(() => { const o = document.getElementById('${openerId}'); return 'opener visible ' + !!(o && o.getClientRects().length) + ', focused ' + (document.activeElement === o); })()`);
      await be.key("Enter", false);
      const isOpen = `(() => { const d = document.getElementById('${dlgId}'); return !!d && d.open; })()`;
      const openMs = await waitTrue(be, isOpen, 8000);
      if (openMs < 0) {
        // WebDriver has two Enter keys (U+E007 "Enter", code NumpadEnter, and U+E006 "Return", code Enter). If only the second opens the dialog, the
        // opener is fine and the harness key was the problem: say so instead of failing.
        let viaReturn = false;
        if (be.name === "firefox") { await be.key("Return", false); await sleep(900); viaReturn = !!(await be.ev(isOpen)); }
        if (!viaReturn) { check("kbd", label + ": opens with Enter on the opener" + info, false, be.name === "firefox" ? "neither U+E007 (Enter) nor U+E006 (Return) opened it; " + before : "not open after 8 s; before the key: " + before); return; }
        check("kbd", label + ": opens with Enter on the opener" + info, true, "opened with U+E006 (Return), NOT with U+E007 (Enter): the key code of the harness, not the page");
      }
      check("kbd", label + ": focus moves inside the dialog on open" + info, await be.ev(`!!document.activeElement && !!document.activeElement.closest('#${dlgId}')`));
      let stayed = true;
      for (let i = 0; i < 25 && stayed; i++) { await be.key("Tab", i % 5 === 4); stayed = await be.ev(`(() => { const e = document.activeElement; return !e || e === document.body || !!e.closest('#${dlgId}'); })()`); }
      check("kbd", label + ": Tab / Shift+Tab never reach the page behind the dialog" + info, stayed);
      await be.key("Escape", false);
      await sleep(500);
      check("kbd", label + ": Escape closes it" + info, await be.ev(`!document.getElementById('${dlgId}').open`));
      const back = await be.ev("document.activeElement && document.activeElement.id");
      check("kbd", label + ": focus returns to the opener" + info, back === (opt.back || openerId), "focus is on #" + back);
    } catch (e) { check("kbd", label + ": ran", false, e.message); }
  };
  // the opener lives in the paperclip menu: open the menu first; closing the dialog gives the focus back to the paperclip button
  await dialogCase("documents window", "t-chat", "docs-btn", "srchdlg", { prep: "(document.getElementById('attach-btn').click(), 1)", back: "attach-btn" });
  await dialogCase("translate window", "t-chat", "tr-btn", "trdlg");
  await dialogCase("assistants manager", "t-chat", "org-manage", "orgdlg");
  await dialogCase("file browser", "t-cfg", "browse2", "dlg");
  try {
    await be.ev("(setTimeout(() => { throw new Error('keyboard check error'); }, 0), 1)");
    await sleep(700);
    await dialogCase("report dialog", "t-chat", "rp-bar-open", "rpdlg");
  } catch (e) { check("kbd", "report dialog: ran", false, e.message); }
}

// Safari's driver does not load file:// pages (every site screenshot was the same blank page), so it gets the site over a local http server
async function suiteSite(be, R, check, saveShot) {
  if (be.name !== "safari") return suiteSiteRun(be, R, check, saveShot, null);
  const root = process.cwd();
  const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".xml": "application/xml", ".txt": "text/plain", ".woff2": "font/woff2", ".ico": "image/x-icon" };
  const srv = http.createServer((req, res) => {
    let p = "/";
    try { p = decodeURIComponent((req.url || "/").split("?")[0].split("#")[0]); } catch (_) {}
    if (p.endsWith("/")) p += "index.html";
    const f = path.resolve(root, "." + p);
    if (!f.startsWith(path.resolve(root) + path.sep) || !exists(f) || fs.statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(f)] || "application/octet-stream" });
    fs.createReadStream(f).pipe(res);
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const base = "http://127.0.0.1:" + srv.address().port + "/";
  try { await suiteSiteRun(be, R, check, saveShot, (p) => base + (p ? p + "/" : "")); } finally { srv.close(); }
}

async function suiteSiteRun(be, R, check, saveShot, urlFor) {
  const root = process.cwd();
  // `web` matches the language-folder pattern but it is the PROGRAM's own page (served by the program, with its scripts from routes that do not
  // exist on file://), not a page of the site: opening it from disk always fails (I18N is not defined, no logo), so it is left out
  const NOT_SITE = new Set(["web"]);
  const langDirs = fs.readdirSync(root, { withFileTypes: true }).filter((d) => d.isDirectory() && /^[a-z]{2,3}$/.test(d.name) && !NOT_SITE.has(d.name) && exists(path.join(root, d.name, "index.html"))).map((d) => d.name).sort();
  if (!exists(path.join(root, "index.html"))) { R.could_not.push("site: no index.html in the repository root"); return; }
  const pages = ["", ...langDirs];
  const VPS = [["desktop", 1280, 900], ["phone", 390, 800]];
  const RTL = new Set(["ar", "ur"]);
  const toUrl = urlFor || ((p) => "file://" + (process.platform === "win32" ? "/" : "") + path.join(root, p, "index.html").replace(/\\/g, "/"));
  let bad = 0;
  for (const [vp, w, h] of VPS) {
    await be.viewport(w, h, vp === "phone");
    for (const p of pages) {
      try {
        await be.nav(toUrl(p));
        const info = await be.ev(PROBE_SITE);
        const lang = p || "en";
        const row = { suite: "site", lang, vp, ...info, errors: [...new Set(be.errors)].slice(0, 4) };
        R.layout.push(row);
        const dirOk = info.dir === (RTL.has(lang) ? "rtl" : "ltr") || (RTL.has(lang) ? false : info.dir === "");
        const ok = !info.over && info.broken.length === 0 && info.raw === 0 && dirOk && row.errors.length === 0;
        if (!ok) bad++;
        if (!ok || lang === "en" || lang === "ar") saveShot(`${be.name}-site-${lang}-${vp}.png`, await be.shot(false));
      } catch (e) { bad++; R.layout.push({ suite: "site", lang: p || "en", vp, error: e.message }); }
    }
  }
  check("site", `${pages.length} pages x 2 viewports: no horizontal overflow, no broken image, no raw key, correct dir${be.caps && be.caps.console_errors ? ", no console error" : ""}`, bad === 0, bad ? bad + " page/viewport combinations have a problem (see layout rows)" : "");
  const phone = R.layout.find((r) => r.suite === "site" && r.vp === "phone" && r.lang === "en");
  if (phone && phone.innerWidth > 420) R.notes.push(`phone viewport: the browser window could not be made narrower than ${phone.innerWidth}px, so the phone rows are not a 390px check in ${be.name}.`);
  try {
    await be.viewport(1280, 900, false);
    await be.nav(toUrl(""));
    const before = await be.ev("document.documentElement.getAttribute('data-theme')");
    await be.ev("(document.getElementById('theme-toggle').click(), 1)");
    await sleep(500);
    const after = await be.ev("document.documentElement.getAttribute('data-theme')");
    check("site", "the theme button changes the theme", before !== after, `${before} -> ${after}`);
  } catch (e) { check("site", "the theme button: ran", false, e.message); }
}

if (require.main === module) main().catch((e) => { console.error("browser-check failed:", e.message); process.exit(0); });
module.exports = { waitTrue, ALL_SUITES, resolveSuites, resolveLangs, WebDriver, Chrome, wsConnect, PROBE_UI, PROBE_SITE, PROBE_STOP, startApp, makeBackend, KEYS, VK };
