// Local network lab for the validate-network and validate-firstrun workflows (D162): OUR OWN node servers on 127.0.0.1 and a
// small client of the app's own HTTP API. No packages, no third-party binary: the only external program used is the `openssl`
// that is preinstalled on the GitHub runners, and only to make a throw-away certificate authority at run time.
//
//   fakeHf       a fake Hugging Face (listing + resolve with Range, optional throttle, optional TLS, tampered or short files)
//   misbehaving  a server that fails in one way per repository name (403 page, 451, 407, cut connection, stall, 500, garbage)
//   proxy        an HTTP proxy (absolute-URI GET and CONNECT) that counts what passed through it, with optional Basic auth
//   makePki      a private CA and server certificates made with openssl (right name, wrong name, unrelated CA)
//   launchApp    starts the executable on a free loopback port with a temporary data folder and profile folder
//
// The app is pointed at the fake Hugging Face with `BURITI_HF_BASE` (loopback only, http or https; D131).
"use strict";
const http = require("http");
const https = require("https");
const net = require("net");
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { spawn, execFileSync } = require("child_process");
const smoke = require("./app-smoke.js");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const sha256Hex = (b) => crypto.createHash("sha256").update(b).digest("hex");
const freePort = () => new Promise((res, rej) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });

// deterministic pseudo-random bytes (xorshift32): same seed, same bytes, fast for tens of MiB
function makeData(size, seed) {
  const b = Buffer.allocUnsafe(size);
  let x = (seed * 2654435761 + 1) >>> 0 || 1;
  for (let i = 0; i < size; i++) { x ^= x << 13; x >>>= 0; x ^= x >>> 17; x ^= x << 5; x >>>= 0; b[i] = x & 255; }
  return b;
}

// ------------------------------------------------------------------------------------------------ the fake Hugging Face
// repos: { "user/repo": { files: [{ path, data?: Buffer, size?, sha256?, serve?: Buffer }] } }
//   data   = the real bytes (size and sha256 are derived)
//   size+sha256 without data = a listing entry only (a file nobody will download: used for the free-space refusal)
//   serve  = the bytes actually sent when they differ from `data` (a tampered or short or long file: the listing keeps the real hash)
// opts: { tls: {key, cert}, throttle: {chunk, delayMs}, headRevision }
async function fakeHf(repos, opts = {}) {
  const log = []; // { t, method, url, range, kind }
  const stats = { bytes_sent: 0, resolve_requests: 0, listing_requests: 0, ranged_requests: 0 };
  const rev = opts.revision || "0123456789abcdef0123456789abcdef01234567";
  const handler = async (req, res) => {
    const u = new URL(req.url, "http://x");
    const entry = { t: Date.now(), method: req.method, url: u.pathname, range: req.headers.range || null };
    log.push(entry);
    let m = /^\/api\/models\/([^/]+\/[^/]+)(?:\/revision\/[^/]+)?$/.exec(u.pathname);
    if (m && repos[m[1]]) {
      stats.listing_requests++;
      const siblings = repos[m[1]].files.map((f) => {
        const size = f.data ? f.data.length : f.size;
        const sha = f.data ? sha256Hex(f.data) : f.sha256;
        return { rfilename: f.path, size, lfs: { sha256: sha, size } };
      });
      const body = JSON.stringify({ id: m[1], sha: rev, private: false, gated: false, tags: [], cardData: { license: "mit" }, siblings });
      res.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(body) });
      return res.end(body);
    }
    m = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(u.pathname);
    if (m && repos[m[1]]) {
      const f = repos[m[1]].files.find((x) => x.path === decodeURIComponent(m[3]));
      if (!f || !(f.serve || f.data)) { res.writeHead(404); return res.end("no"); }
      stats.resolve_requests++;
      const buf = f.serve || f.data;
      let start = 0;
      let status = 200;
      const hdr = { "content-type": "application/octet-stream", "accept-ranges": "bytes" };
      const rg = /^bytes=(\d+)-$/.exec(req.headers.range || "");
      if (rg && +rg[1] < buf.length) { start = +rg[1]; status = 206; stats.ranged_requests++; hdr["content-range"] = `bytes ${start}-${buf.length - 1}/${buf.length}`; entry.start = start; }
      hdr["content-length"] = buf.length - start;
      res.writeHead(status, hdr);
      if (req.method === "HEAD") return res.end();
      const chunk = opts.throttle ? opts.throttle.chunk : 1 << 20;
      let closed = false;
      res.on("close", () => { closed = true; });
      for (let i = start; i < buf.length && !closed; i += chunk) {
        const part = buf.subarray(i, Math.min(buf.length, i + chunk));
        if (!res.write(part)) await new Promise((r) => { const on = () => { res.off("drain", on); res.off("close", on); r(); }; res.once("drain", on); res.once("close", on); });
        stats.bytes_sent += part.length;
        entry.sent = (entry.sent || 0) + part.length;
        if (opts.throttle) await sleep(opts.throttle.delayMs);
      }
      return res.end();
    }
    res.writeHead(404, { "content-type": "application/json" });
    res.end("{}");
  };
  const server = opts.tls ? https.createServer({ key: opts.tls.key, cert: opts.tls.cert }, handler) : http.createServer(handler);
  server.on("tlsClientError", (e) => log.push({ t: Date.now(), tls_error: String(e.message || e).slice(0, 120) }));
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  return { port, base: `${opts.tls ? "https" : "http"}://127.0.0.1:${port}`, log, stats, close: () => new Promise((r) => { server.closeAllConnections && server.closeAllConnections(); server.close(() => r()); }) };
}

// ---------------------------------------------------------------------------------------- a server that misbehaves per repo
// The repository name picks the behaviour: GET /api/models/<user>/<mode>. Used with /api/hf/lookup on a loopback BURITI_HF_BASE.
async function misbehaving(opts = {}) {
  const log = [];
  const server = http.createServer((req, res) => {
    const m = /^\/api\/models\/([^/]+)\/([^/?]+)/.exec(req.url);
    const mode = m ? m[2] : "";
    log.push({ t: Date.now(), mode });
    switch (mode) {
      case "blocked-html": res.writeHead(403, { "content-type": "text/html" }); return res.end("<html><body>Blocked by the company firewall</body></html>");
      case "no-type-403": res.writeHead(403); return res.end("blocked");
      case "legal-451": res.writeHead(451, { "content-type": "text/html" }); return res.end("<html>Unavailable for legal reasons</html>");
      case "proxy-407": res.writeHead(407, { "proxy-authenticate": "Basic" }); return res.end("login");
      case "json-403": res.writeHead(403, { "content-type": "application/json" }); return res.end("{\"error\":\"nope\"}");
      case "server-500": res.writeHead(500); return res.end("oops");
      case "garbage": res.writeHead(200, { "content-type": "application/json" }); return res.end("this is not json");
      case "cut": return req.socket.destroy(); // the connection is cut before any answer
      case "stall": return; // accepts and never answers (the app's read timeout ends it)
      default: res.writeHead(404, { "content-type": "application/json" }); return res.end("{}");
    }
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  return { port, base: `http://127.0.0.1:${port}`, log, close: () => new Promise((r) => { server.closeAllConnections && server.closeAllConnections(); server.close(() => r()); }) };
}

// ------------------------------------------------------------------------------------------------------------- the proxy
// mode: "forward" (default) | "refuse-connect" (CONNECT answered 403) | "always-407" | "stall" (accepts and says nothing)
// auth: { user, pass } = Basic proxy authentication is required (407 without it or with a wrong one)
async function proxy(opts = {}) {
  const mode = opts.mode || "forward";
  const log = []; // { kind: "http"|"connect", target, auth_ok, auth_sent }
  const stats = { requests: 0, tunnels: 0, bytes_to_client: 0, bytes_to_server: 0 };
  const expected = opts.auth ? "Basic " + Buffer.from(`${opts.auth.user}:${opts.auth.pass}`).toString("base64") : null;
  const authState = (h) => ({ auth_sent: !!h["proxy-authorization"], auth_ok: !expected || h["proxy-authorization"] === expected });
  const server = http.createServer((req, res) => {
    stats.requests++;
    const a = authState(req.headers);
    log.push({ kind: "http", target: req.url, ...a });
    if (mode === "stall") return;
    if (mode === "always-407" || !a.auth_ok) { res.writeHead(407, { "proxy-authenticate": 'Basic realm="buriti-test"', "content-length": 0 }); return res.end(); }
    let u;
    try { u = new URL(req.url); } catch (_) { res.writeHead(400); return res.end(); }
    const headers = { ...req.headers };
    delete headers["proxy-authorization"]; delete headers["proxy-connection"];
    const up = http.request({ host: u.hostname, port: u.port || 80, method: req.method, path: u.pathname + u.search, headers }, (ur) => {
      res.writeHead(ur.statusCode, ur.headers);
      ur.on("data", (c) => { stats.bytes_to_client += c.length; });
      ur.pipe(res);
    });
    up.on("error", () => { try { res.writeHead(502); res.end(); } catch (_) {} });
    req.pipe(up);
  });
  const sockets = new Set();
  server.on("connection", (s) => { sockets.add(s); s.on("close", () => sockets.delete(s)); });
  server.on("connect", (req, client, head) => {
    const a = authState(req.headers);
    log.push({ kind: "connect", target: req.url, ...a });
    if (mode === "stall") return;
    if (mode === "refuse-connect") { client.end("HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"); return; }
    if (mode === "always-407" || !a.auth_ok) { client.end('HTTP/1.1 407 Proxy Authentication Required\r\nproxy-authenticate: Basic realm="buriti-test"\r\ncontent-length: 0\r\nconnection: close\r\n\r\n'); return; }
    const [h, p] = req.url.split(":");
    const up = net.connect(+p, h, () => {
      stats.tunnels++;
      client.write("HTTP/1.1 200 Connection Established\r\n\r\n");
      if (head && head.length) up.write(head);
      client.on("data", (c) => { stats.bytes_to_server += c.length; });
      up.on("data", (c) => { stats.bytes_to_client += c.length; });
      client.pipe(up); up.pipe(client);
    });
    up.on("error", () => client.destroy());
    client.on("error", () => up.destroy());
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  return { port, url: `http://127.0.0.1:${port}`, log, stats, close: () => new Promise((r) => { for (const s of sockets) s.destroy(); server.close(() => r()); }), reset: () => { log.length = 0; for (const k of Object.keys(stats)) stats[k] = 0; } };
}

// -------------------------------------------------------------------------------------------- a private CA made with openssl
// Returns file paths and the PEM text. Throws a clear error when `openssl` cannot be run (the caller records "could not run").
function opensslVersion() {
  try { return String(execFileSync("openssl", ["version"], { encoding: "utf8", timeout: 20000 })).trim(); } catch (e) { return null; }
}
function makePki(dir) {
  fs.mkdirSync(dir, { recursive: true });
  const ossl = (args) => execFileSync("openssl", args, { cwd: dir, stdio: ["ignore", "pipe", "pipe"], timeout: 60000 });
  const w = (n, t) => fs.writeFileSync(path.join(dir, n), t);
  const reqCnf = (cn, ext) => `[req]\ndistinguished_name = dn\nprompt = no\n${ext ? "x509_extensions = ext\n" : ""}[dn]\nCN = ${cn}\n${ext ? "[ext]\n" + ext : ""}`;
  const leafExt = (san) => `basicConstraints = CA:FALSE\nkeyUsage = critical, digitalSignature, keyEncipherment\nextendedKeyUsage = serverAuth\nsubjectAltName = ${san}\n`;
  const caExt = "basicConstraints = critical, CA:TRUE\nkeyUsage = critical, keyCertSign, cRLSign\nsubjectKeyIdentifier = hash\n";
  const makeCa = (name, cn) => {
    w(name + ".cnf", reqCnf(cn, caExt));
    ossl(["genrsa", "-out", name + ".key", "2048"]);
    ossl(["req", "-x509", "-new", "-key", name + ".key", "-sha256", "-days", "2", "-config", name + ".cnf", "-out", name + ".pem"]);
  };
  const makeLeaf = (name, ca, san) => {
    w(name + ".cnf", reqCnf("buriti-test-server", null));
    w(name + ".ext", leafExt(san));
    ossl(["genrsa", "-out", name + ".key", "2048"]);
    ossl(["req", "-new", "-key", name + ".key", "-config", name + ".cnf", "-out", name + ".csr"]);
    ossl(["x509", "-req", "-in", name + ".csr", "-CA", ca + ".pem", "-CAkey", ca + ".key", "-CAcreateserial", "-days", "2", "-sha256", "-extfile", name + ".ext", "-out", name + ".pem"]);
  };
  makeCa("ca", "Buriti Test CA (throw-away)");
  makeCa("otherca", "Buriti Unrelated Test CA (throw-away)");
  makeLeaf("server", "ca", "IP:127.0.0.1, DNS:localhost");
  makeLeaf("wrongname", "ca", "DNS:wrong-name.example.test");
  const rd = (n) => fs.readFileSync(path.join(dir, n));
  return {
    dir, version: opensslVersion(),
    caFile: path.join(dir, "ca.pem"), otherCaFile: path.join(dir, "otherca.pem"),
    server: { key: rd("server.key"), cert: rd("server.pem") },
    wrongName: { key: rd("wrongname.key"), cert: rd("wrongname.pem") },
    // a self-signed server certificate that no CA signed
    selfSigned: (() => { w("self.cnf", reqCnf("127.0.0.1", leafExt("IP:127.0.0.1").replace(/^/, ""))); ossl(["genrsa", "-out", "self.key", "2048"]); ossl(["req", "-x509", "-new", "-key", "self.key", "-sha256", "-days", "2", "-config", "self.cnf", "-out", "self.pem"]); return { key: rd("self.key"), cert: rd("self.pem") }; })(),
  };
}

// ----------------------------------------------------------------------------------------------------- the app and its API
// A copy of the launch of tools/app-smoke.js that also hands back the process, because the lab must kill -9 it.
// env keeps the user's real profile out of the way: BURITI_HOME and BURITI_KEY_FILE are always set unless `profile` is false.
const PROXY_VARS = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy", "BURITI_CA_FILE", "BURITI_HF_BASE", "BURITI_PORT", "BURITI_HOME", "BURITI_KEY_FILE"];
async function launchApp({ exe, home, keyFile, env = {}, port, timeoutMs = 60000, profile = true, cwd }) {
  const base = { ...process.env };
  for (const k of PROXY_VARS) delete base[k];
  const e = { ...base, BURITI_NO_BROWSER: "1", ...env };
  for (const k of Object.keys(e)) if (e[k] === null || e[k] === undefined) delete e[k]; // a null in `env` removes the variable
  if (home) e.BURITI_HOME = home;
  if (profile && keyFile) e.BURITI_KEY_FILE = keyFile;
  if (port !== null) e.BURITI_PORT = String(port || (await freePort()));
  else if (!(env && env.BURITI_PORT)) delete e.BURITI_PORT;
  const t0 = Date.now();
  const proc = spawn(exe, [], { env: e, stdio: ["ignore", "pipe", "pipe"], cwd });
  let out = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (out += d));
  let exited = null;
  proc.on("exit", (code, sig) => { exited = { code, signal: sig }; });
  proc.on("error", (er) => { out += "\n[spawn error] " + er.message; exited = { code: null, signal: "spawn-error" }; });
  let m = null;
  while (!m && Date.now() - t0 < timeoutMs && !exited) {
    m = /http:\/\/127\.0\.0\.1:(\d+)\/#token=([0-9a-f]+)/.exec(out);
    if (!m) await sleep(100);
  }
  if (!m) m = /http:\/\/127\.0\.0\.1:(\d+)\/#token=([0-9a-f]+)/.exec(out);
  const app = { ok: !!m, port: m ? +m[1] : null, token: m ? m[2] : null, pid: proc.pid, proc, startup_ms: Date.now() - t0, log: () => out, exited: () => exited };
  app.kill9 = async () => { // SIGKILL on Unix, TerminateProcess on Windows: no cleanup code of the program runs
    if (exited) return exited;
    try { proc.kill("SIGKILL"); } catch (_) {}
    for (let i = 0; i < 100 && !exited; i++) await sleep(50);
    return exited || { code: null, signal: "still-running" };
  };
  app.stop = async () => {
    if (exited) return exited;
    try { proc.kill(); } catch (_) {}
    for (let i = 0; i < 100 && !exited; i++) await sleep(100);
    if (!exited) return app.kill9();
    return exited;
  };
  const baseUrl = `http://127.0.0.1:${app.port}`;
  app.base = baseUrl;
  app.call = (method, p, body, o = {}) => {
    const headers = o.auth === false ? {} : { "X-Buriti-Token": app.token };
    if (o.key) headers.Authorization = "Bearer " + o.key;
    if (body !== undefined) headers["content-type"] = "application/json";
    return fetch(baseUrl + p, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(o.timeoutMs || 30000) });
  };
  app.json = async (method, p, body, o) => { const r = await app.call(method, p, body, o); const t = await r.text(); let j = null; try { j = JSON.parse(t); } catch (_) {} return { status: r.status, j, text: t }; };
  return app;
}

// The code of an error the app returned as text (`{"code":"err_...","args":[...],"en":"..."}`), or null.
function codeOf(text) {
  try { const j = JSON.parse(String(text)); return j && typeof j.code === "string" ? j.code : null; } catch (_) { return null; }
}
function enOf(text) {
  try { const j = JSON.parse(String(text)); return j && typeof j.en === "string" ? j.en : String(text); } catch (_) { return String(text); }
}

// Polls /api/downloads until the job `id` is done or failed. onPoll(progress) runs at every reading.
async function waitDownload(app, id, { timeoutMs = 300000, pollMs = 100, onPoll } = {}) {
  const t0 = Date.now();
  let last = null;
  while (Date.now() - t0 < timeoutMs) {
    const d = await app.json("GET", "/api/downloads");
    last = d.j && Array.isArray(d.j) ? d.j.find((x) => x.id === id) || last : last;
    if (last && onPoll) onPoll(last);
    if (last && (last.state === "done" || last.state === "error")) return last;
    await sleep(pollMs);
  }
  return last ? { ...last, state: "timeout" } : { state: "timeout" };
}

const listDir = (d) => { try { return fs.readdirSync(d); } catch (_) { return []; } };
const mkTemp = (tag) => fs.mkdtempSync(path.join(os.tmpdir(), "buriti-" + tag + "-"));
const rmrf = (p) => { try { fs.rmSync(p, { recursive: true, force: true }); } catch (_) {} };
const fileSha = (f) => sha256Hex(fs.readFileSync(f));
const modeOf = (p) => { try { return (fs.statSync(p).mode & 0o777).toString(8).padStart(3, "0"); } catch (_) { return null; } };

// each step is also printed when it ends, so a log shows where a long run is (and keeps what it learned if the run is cut)
const live = (tag, name, detail) => console.log("  [" + new Date().toISOString().slice(11, 19) + "] " + tag + " " + name + (detail ? " -- " + String(detail).slice(0, 200) : ""));
// A tiny recorder of named steps, the same shape as tools/app-smoke.js (name, ok, detail, ms)
function recorder(redactFn) {
  const steps = [];
  let redact = redactFn || ((s) => String(s));
  return {
    steps,
    setRedact: (f) => { redact = f; },
    redact: (s) => redact(s),
    async step(name, fn) {
      const t = Date.now();
      try {
        const d = await fn();
        steps.push({ name, ok: true, ms: Date.now() - t, detail: d === undefined ? undefined : redact(typeof d === "string" ? d : JSON.stringify(d)).slice(0, 400) });
        live("PASS", name, steps[steps.length - 1].detail);
        return true;
      } catch (e) {
        steps.push({ name, ok: false, ms: Date.now() - t, detail: redact(e && e.message ? e.message : e).slice(0, 500) });
        live("FAIL", name, steps[steps.length - 1].detail);
        return false;
      }
    },
    skip(name, why) { steps.push({ name, ok: null, detail: "skipped: " + why }); },
    note(name, detail) { steps.push({ name, ok: null, detail: "NOT RUN: " + detail }); },
  };
}
const need = (c, msg) => { if (!c) throw new Error(msg); };

module.exports = { sleep, sha256Hex, freePort, makeData, fakeHf, misbehaving, proxy, makePki, opensslVersion, launchApp, codeOf, enOf, waitDownload, listDir, mkTemp, rmrf, fileSha, modeOf, recorder, need, makeRedactor: smoke.makeRedactor, pickModel: smoke.pickModel };
