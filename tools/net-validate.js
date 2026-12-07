// Network paths of the release program, run for real (D162, manual workflow validate-network.yml; also runnable on a developer machine).
// Own program only: it starts the executable on 127.0.0.1 with temporary data and profile folders and points it at OUR OWN node servers
// (tools/netlab.js). The only external things are the preinstalled `openssl` (a throw-away CA) and, for one step, the real
// Hugging Face (data files whose SHA-256 the program checks; nothing is executed).
//
//   node tools/net-validate.js --bin target/release/buriti [--out ci-out] [--only proxy,tls,classify,split] [--skip-real] [--skip-stall]
//
// Sections (each step is pass / FAIL / skipped; "NOT RUN" says why a step could not be run):
//   proxy     the settings route of D138 (PUT /api/network): a download goes THROUGH a local HTTP proxy (the proxy counts the bytes), the
//             NO_PROXY list bypasses it, proxy credentials, a wrong password, HTTPS through CONNECT, the connection test button
//   tls       a local HTTPS server with a certificate signed by a private CA made with openssl: refused without the CA, accepted with
//             BURITI_CA_FILE, refused with another CA or a wrong name, the CA cannot be added through the web settings; SHA-256
//             acceptance and refusal (tampered, short, long) with local data
//   classify  D147: certificate / proxy / dns / blocked / timeout, each against a server (or proxy) of ours that fails in that way
//   split     a real small split download (ngxson/tinyllama_split_test), kill -9 in the middle of a download and resume, the free-space
//             refusal, the first shard visible last (nothing half done shows as a model)
// Output: <out>/network.json, read by tools/ci-network.js (section `network` of the CI report). Exit 0 when no step failed.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const L = require("./netlab.js");

const SCHEMA = "buriti-network/1";
const { sleep, need, sha256Hex } = L;
const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
const flag = (n) => process.argv.includes("--" + n);
const REAL_REPO = "ngxson/tinyllama_split_test";

// the codes this validation expects; a mismatch is a FINDING (the documented behaviour of D138/D147 is not what the program does)
const CLASSIFY_CASES = [
  // [case, how, expected code, why]
  ["blocked-html", "server", "err_dl_blocked", "an HTML 403 page (a firewall or proxy block page)"],
  ["no-type-403", "server", "err_dl_blocked", "a 403 without a content type"],
  ["legal-451", "server", "err_dl_blocked", "451 unavailable for legal reasons"],
  ["proxy-407", "server", "err_dl_proxy", "407 proxy authentication required"],
  ["cut", "server", "err_dl_blocked", "the connection is cut before any answer"],
  ["json-403", "server", "err_hf_not_found", "a JSON 403 is the site refusing a request, not a block"],
  ["server-500", "server", "err_hf_status", "an HTTP 500"],
  ["garbage", "server", "err_hf_reply", "200 with a body that is not JSON"],
];

async function run(opts) {
  const exe = opts.exe;
  const out = opts.out || "ci-out";
  fs.mkdirSync(out, { recursive: true });
  const only = opts.only ? new Set(opts.only.split(",")) : null;
  const want = (s) => !only || only.has(s);
  const secrets = [];
  const temps = [];
  const redact = L.makeRedactor(secrets);
  const R = { schema: SCHEMA, platform: process.platform, arch: process.arch, node: process.version, openssl: L.opensslVersion(), binary: null, sections: {}, facts: {}, notes: [] };
  const sec = (name, what) => { const r = L.recorder(redact); R.sections[name] = { what, steps: r.steps, facts: {} }; return r; };
  const mk = (tag) => { const d = L.mkTemp(tag); temps.push(d); secrets.push(d); return d; };
  let apps = [];
  const start = async (o) => {
    const home = o.home || mk("net-home");
    const prof = o.prof || mk("net-prof");
    const a = await L.launchApp({ exe, home, keyFile: path.join(prof, "Buriti", "key.bin"), env: o.env || {}, port: o.port });
    a.home = home; a.prof = prof; a.models = path.join(home, "models");
    if (a.token) secrets.push(a.token);
    apps.push(a);
    need(a.ok, "the program did not start: " + redact(a.log().slice(0, 300)));
    return a;
  };
  const closeApp = async (a) => { try { await a.stop(); } catch (_) {} };
  const servers = [];
  const own = (s) => { servers.push(s); return s; };

  try {
    if (!fs.existsSync(exe)) { R.notes.push("the executable was not found: " + path.basename(exe)); return finish(R, out, temps, servers, apps, redact); }
    R.binary = { file: path.basename(exe), bytes: fs.statSync(exe).size };

    // ------------------------------------------------------------------------------------------------ proxy
    if (want("proxy")) {
      const rec = sec("proxy", "downloads through a local HTTP proxy (D138 settings route), the NO_PROXY list, credentials, CONNECT, the connection test");
      const data = L.makeData(6 << 20, 11);
      const files = {};
      for (const n of ["p1", "p2", "p3", "p4", "p5", "p6"]) files[`user/${n}`] = { files: [{ path: `${n}-Q4.gguf`, data: L.makeData(6 << 20, 100 + +n[1]) }] };
      void data;
      const hf = own(await L.fakeHf(files));
      const px = own(await L.proxy());
      const pass = "pw-" + crypto.randomBytes(6).toString("hex");
      secrets.push(pass);
      const pxAuth = own(await L.proxy({ auth: { user: "ana", pass } }));
      let app = null;
      try {
        app = await start({ env: { BURITI_HF_BASE: hf.base } });
        const dl = async (n) => {
          const f = `${n}-Q4.gguf`;
          const j = await app.json("POST", "/api/hf/download", { input: `user/${n}`, file: f });
          if (j.status !== 200) throw new Error(`download refused: status ${j.status} ${L.codeOf(j.text) || redact(j.text).slice(0, 120)}`);
          const p = await L.waitDownload(app, j.j.id, { timeoutMs: 120000 });
          if (p.state !== "done") throw new Error(`state ${p.state} ${L.codeOf(p.message) || ""} ${redact(L.enOf(p.message || "")).slice(0, 160)}`);
          const file = path.join(app.models, f);
          need(fs.existsSync(file), "the model file is not in the models folder");
          need(L.fileSha(file) === sha256Hex(files[`user/${n}`].files[0].data), "the SHA-256 of the file differs from the data the server holds");
          return fs.statSync(file).size;
        };
        const size = 6 << 20;
        await rec.step("without a proxy the download goes straight to the server (the proxy saw nothing)", async () => {
          const n = await dl("p1");
          need(px.stats.requests === 0 && px.stats.tunnels === 0, "the proxy saw " + px.stats.requests + " requests although none was set");
          need(hf.stats.resolve_requests >= 1, "the server saw no download request");
          return `${n} bytes, direct`;
        });
        await rec.step("PUT /api/network saves the proxy address and GET /api/network shows it back", async () => {
          const r = await app.json("PUT", "/api/network", { proxy_url: px.url, proxy_user: "", no_proxy: "" });
          need(r.status === 200, "status " + r.status + " " + redact(r.text).slice(0, 120));
          const g = await app.json("GET", "/api/network");
          need(g.j && g.j.proxy_url === px.url, "proxy_url not shown: " + redact(g.text).slice(0, 100));
          const nj = path.join(app.home, "network.json");
          need(fs.existsSync(nj), "network.json was not written in the data folder");
        });
        await rec.step("with the proxy set (no NO_PROXY) the bytes really pass through the proxy", async () => {
          px.reset();
          const hfBefore = hf.stats.bytes_sent;
          const n = await dl("p2");
          const targets = px.log.map((x) => x.kind + " " + x.target.replace(hf.base, "<hf>"));
          need(px.log.some((x) => x.kind === "http" && /\/user\/p2\/resolve\//.test(x.target)), "the proxy did not see the file request: " + targets.join(" | ").slice(0, 200));
          need(px.log.some((x) => x.kind === "http" && /\/api\/models\/user\/p2/.test(x.target)), "the proxy did not see the listing request");
          need(px.stats.bytes_to_client >= n, `the proxy carried ${px.stats.bytes_to_client} bytes to the client, less than the file (${n})`);
          need(hf.stats.bytes_sent - hfBefore >= n, "the server sent fewer bytes than the file");
          rec.steps.length && (R.sections.proxy.facts.through_proxy = { requests: px.stats.requests, bytes_to_client: px.stats.bytes_to_client, file_bytes: n });
          return `${px.stats.requests} requests, ${px.stats.bytes_to_client} bytes carried (file ${n} bytes)`;
        });
        await rec.step("the NO_PROXY list bypasses the proxy: nothing passes through it, the download still works", async () => {
          const r = await app.json("PUT", "/api/network", { proxy_url: px.url, no_proxy: "127.0.0.1,localhost" });
          need(r.status === 200, "status " + r.status);
          px.reset();
          const n = await dl("p3");
          need(px.stats.requests === 0 && px.stats.tunnels === 0, `the proxy still saw ${px.stats.requests} requests with 127.0.0.1 in NO_PROXY`);
          return `${n} bytes, 0 requests through the proxy`;
        });
        await rec.step("proxy with credentials: Proxy-Authorization is sent, the password is never shown by the API and is stored apart (mode 0600 on Unix)", async () => {
          const r = await app.json("PUT", "/api/network", { proxy_url: pxAuth.url, proxy_user: "ana", proxy_password: pass, no_proxy: "" });
          need(r.status === 200, "status " + r.status + " " + redact(r.text).slice(0, 100));
          const g = await app.json("GET", "/api/network");
          need(g.j && g.j.has_password === true, "has_password is not true");
          need(!r.text.includes(pass) && !g.text.includes(pass), "the password is in an API answer");
          pxAuth.reset();
          const n = await dl("p4");
          need(pxAuth.log.length >= 2 && pxAuth.log.every((x) => x.auth_sent && x.auth_ok), "some request reached the proxy without the right Proxy-Authorization: " + JSON.stringify(pxAuth.log.map((x) => [x.auth_sent, x.auth_ok])));
          need(!fs.readFileSync(path.join(app.home, "network.json"), "utf8").includes(pass), "the password is in network.json");
          const pf = path.join(app.prof, "Buriti", "proxy-password.txt");
          need(fs.existsSync(pf), "proxy-password.txt is not in the profile folder next to the history key");
          const mode = L.modeOf(pf);
          R.sections.proxy.facts.password_file_mode = mode;
          if (process.platform !== "win32") need(mode === "600", "proxy-password.txt has mode " + mode);
          return `${n} bytes, ${pxAuth.log.length} authenticated requests, password file mode ${mode}`;
        });
        await rec.step("a wrong proxy password ends in err_dl_proxy and no half file is left", async () => {
          await app.json("PUT", "/api/network", { proxy_url: pxAuth.url, proxy_user: "ana", proxy_password: "wrong-" + pass, no_proxy: "" });
          const j = await app.json("POST", "/api/hf/download", { input: "user/p5", file: "p5-Q4.gguf" });
          need(j.status === 400, "status " + j.status);
          need(L.codeOf(j.text) === "err_dl_proxy", "code " + L.codeOf(j.text) + ": " + redact(L.enOf(j.text)).slice(0, 140));
          need(!L.listDir(app.models).some((x) => x.startsWith("p5")), "files of the refused download exist: " + L.listDir(app.models).join(","));
          return "err_dl_proxy: " + redact(L.enOf(j.text)).slice(0, 140);
        });
        await rec.step("turning the proxy off goes direct again", async () => {
          const r = await app.json("PUT", "/api/network", { proxy_url: "" });
          need(r.status === 200, "status " + r.status);
          pxAuth.reset(); px.reset();
          const n = await dl("p6");
          need(pxAuth.stats.requests === 0 && px.stats.requests === 0, "a proxy still saw requests");
          return `${n} bytes, direct`;
        });
        void size;
      } finally { if (app) await closeApp(app); }

      // an environment proxy: observed, not asserted (reqwest reads the usual variables; the program documents that they still apply)
      await rec.step("OBSERVED: HTTP_PROXY in the environment (no setting) is used by the download", async () => {
        const a = await start({ env: { BURITI_HF_BASE: hf.base, HTTP_PROXY: px.url, http_proxy: px.url } });
        try {
          px.reset();
          const j = await a.json("POST", "/api/hf/lookup", { input: "user/p6" });
          const used = px.stats.requests > 0;
          R.sections.proxy.facts.env_http_proxy_used = used;
          return `lookup status ${j.status}; the proxy ${used ? "WAS" : "was NOT"} used (informational; the NO_PROXY of the environment was not set)`;
        } finally { await closeApp(a); }
      });

      // D184: the other usual variables, observed the same way (the library reads ALL_PROXY, HTTPS_PROXY, HTTP_PROXY and NO_PROXY, upper or lower case)
      await rec.step("OBSERVED: ALL_PROXY in the environment (no setting) is used by the download", async () => {
        const a = await start({ env: { BURITI_HF_BASE: hf.base, ALL_PROXY: px.url, all_proxy: px.url } });
        try {
          px.reset();
          const j = await a.json("POST", "/api/hf/lookup", { input: "user/p6" });
          const used = px.stats.requests > 0;
          R.sections.proxy.facts.env_all_proxy_used = used;
          return `lookup status ${j.status}; the proxy ${used ? "WAS" : "was NOT"} used (informational)`;
        } finally { await closeApp(a); }
      });
      await rec.step("OBSERVED: NO_PROXY in the environment (with HTTP_PROXY set) keeps 127.0.0.1 away from the proxy", async () => {
        const a = await start({ env: { BURITI_HF_BASE: hf.base, HTTP_PROXY: px.url, http_proxy: px.url, NO_PROXY: "127.0.0.1", no_proxy: "127.0.0.1" } });
        try {
          px.reset();
          const j = await a.json("POST", "/api/hf/lookup", { input: "user/p6" });
          const bypassed = px.stats.requests === 0;
          R.sections.proxy.facts.env_no_proxy_bypassed = bypassed;
          return `lookup status ${j.status}; the proxy ${bypassed ? "saw nothing (NO_PROXY honoured)" : "STILL saw " + px.stats.requests + " request(s) (NO_PROXY of the environment not honoured)"} (informational)`;
        } finally { await closeApp(a); }
      });

      // HTTPS through CONNECT, with a private CA
      const pkiDir = mk("net-pki");
      let pki = null;
      try { pki = L.makePki(pkiDir); } catch (e) { rec.note("HTTPS through the proxy (CONNECT)", "openssl could not make the test CA: " + redact(e.message).slice(0, 200)); }
      if (pki) {
        const tfiles = { "user/s1": { files: [{ path: "s1-Q4.gguf", data: L.makeData(5 << 20, 21) }] }, "user/s2": { files: [{ path: "s2-Q4.gguf", data: L.makeData(5 << 20, 22) }] } };
        const tl = own(await L.fakeHf(tfiles, { tls: pki.server }));
        const a = await start({ env: { BURITI_HF_BASE: tl.base, BURITI_CA_FILE: pki.caFile } });
        try {
          await rec.step("HTTPS through the proxy: CONNECT to the server, the encrypted bytes pass through the proxy", async () => {
            const r = await a.json("PUT", "/api/network", { proxy_url: px.url, no_proxy: "" });
            need(r.status === 200, "status " + r.status);
            px.reset();
            const j = await a.json("POST", "/api/hf/download", { input: "user/s1", file: "s1-Q4.gguf" });
            need(j.status === 200, "refused: " + (L.codeOf(j.text) || redact(j.text).slice(0, 100)));
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "done", "state " + p.state + " " + redact(L.enOf(p.message || "")).slice(0, 150));
            need(px.log.some((x) => x.kind === "connect" && x.target === "127.0.0.1:" + tl.port), "no CONNECT 127.0.0.1:" + tl.port + " in " + JSON.stringify(px.log.map((x) => x.kind + " " + x.target)));
            need(px.stats.tunnels >= 1 && px.stats.bytes_to_client >= 5 << 20, `tunnels ${px.stats.tunnels}, bytes ${px.stats.bytes_to_client}`);
            need(L.fileSha(path.join(a.models, "s1-Q4.gguf")) === sha256Hex(tfiles["user/s1"].files[0].data), "SHA-256 differs");
            return `${px.stats.tunnels} tunnel(s), ${px.stats.bytes_to_client} bytes carried`;
          });
          await rec.step("HTTPS with 127.0.0.1 in NO_PROXY goes straight to the server (no CONNECT)", async () => {
            await a.json("PUT", "/api/network", { proxy_url: px.url, no_proxy: "127.0.0.1" });
            px.reset();
            const j = await a.json("POST", "/api/hf/download", { input: "user/s2", file: "s2-Q4.gguf" });
            need(j.status === 200, "refused: " + (L.codeOf(j.text) || redact(j.text).slice(0, 100)));
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "done", "state " + p.state);
            need(px.stats.tunnels === 0 && px.log.length === 0, "the proxy saw " + px.log.length + " requests");
          });
        } finally { await closeApp(a); }
        // D184: HTTPS_PROXY of the environment (no setting), observed
        const tfiles2 = { "user/s3": { files: [{ path: "s3-Q4.gguf", data: L.makeData(2 << 20, 23) }] } };
        const tl2 = own(await L.fakeHf(tfiles2, { tls: pki.server }));
        const a2 = await start({ env: { BURITI_HF_BASE: tl2.base, BURITI_CA_FILE: pki.caFile, HTTPS_PROXY: px.url, https_proxy: px.url } });
        try {
          await rec.step("OBSERVED: HTTPS_PROXY in the environment (no setting) carries the HTTPS download through a CONNECT tunnel", async () => {
            px.reset();
            const j = await a2.json("POST", "/api/hf/download", { input: "user/s3", file: "s3-Q4.gguf" });
            if (j.status !== 200) return "refused: " + (L.codeOf(j.text) || redact(j.text).slice(0, 100)) + " (informational)";
            const p = await L.waitDownload(a2, j.j.id, { timeoutMs: 120000 });
            const tunnel = px.stats.tunnels >= 1;
            R.sections.proxy.facts.env_https_proxy_used = tunnel;
            return `state ${p.state}; the proxy ${tunnel ? "WAS" : "was NOT"} used for the CONNECT (informational)`;
          });
        } finally { await closeApp(a2); }

        // the connection test button (POST /api/network/test): the targets are the real sites, the failure is made by OUR proxy
        const refusing = own(await L.proxy({ mode: "refuse-connect" }));
        const deny407 = own(await L.proxy({ mode: "always-407" }));
        const closedPort = await L.freePort();
        const b = await start({ env: {} });
        try {
          const probe = async (url) => {
            const r = await b.json("PUT", "/api/network", { proxy_url: url, no_proxy: "" });
            need(r.status === 200, "save status " + r.status);
            const t = await b.json("POST", "/api/network/test", {}, { timeoutMs: 120000 });
            need(t.status === 200 && t.j && Array.isArray(t.j.results) && t.j.results.length, "status " + t.status);
            return t.j.results.map((x) => x.kind);
          };
          await rec.step("connection test: a proxy that is not listening is reported once as `proxy`", async () => {
            const k = await probe(`http://127.0.0.1:${closedPort}`);
            need(k.length === 1 && k[0] === "proxy", "kinds " + k.join(","));
          });
          await rec.step("connection test: a proxy that refuses CONNECT with 403 gives `blocked` for every target", async () => {
            const k = await probe(refusing.url);
            R.sections.proxy.facts.test_button_refused_connect = k;
            need(k.every((x) => x === "blocked"), "kinds " + k.join(","));
          });
          await rec.step("connection test: a proxy that wants a login (407 to CONNECT) gives `proxy`", async () => {
            const k = await probe(deny407.url);
            R.sections.proxy.facts.test_button_407 = k;
            need(k.every((x) => x === "proxy"), "kinds " + k.join(","));
          });
        } finally { await closeApp(b); }
      }
    }

    // ------------------------------------------------------------------------------------------------ tls
    if (want("tls")) {
      const rec = sec("tls", "a local HTTPS server with a certificate signed by a private CA made at run time with openssl; SHA-256 paths with local data");
      let pki = null;
      try { pki = L.makePki(mk("net-pki2")); } catch (e) { rec.note("the private CA", "openssl could not make it: " + redact(e.message).slice(0, 200)); }
      if (pki) {
        R.facts.openssl_version = pki.version;
        const good = L.makeData(2 << 20, 31);
        const tamper = Buffer.from(good); tamper[tamper.length >> 1] ^= 1;
        const repos = {
          "user/good": { files: [{ path: "good-Q4.gguf", data: good }] },
          "user/tampered": { files: [{ path: "tampered-Q4.gguf", data: good, serve: tamper }] },
          "user/short": { files: [{ path: "short-Q4.gguf", data: good, serve: good.subarray(0, good.length - 5000) }] },
          "user/long": { files: [{ path: "long-Q4.gguf", data: good, serve: Buffer.concat([good, Buffer.alloc(5000, 7)]) }] },
        };
        const srv = own(await L.fakeHf(repos, { tls: pki.server }));
        const srvWrong = own(await L.fakeHf(repos, { tls: pki.wrongName }));
        const srvSelf = own(await L.fakeHf(repos, { tls: pki.selfSigned }));
        const lookup = async (a, repo) => a.json("POST", "/api/hf/lookup", { input: repo }, { timeoutMs: 60000 });
        const refusedAs = async (a, repo, code) => {
          const r = await lookup(a, repo);
          need(r.status === 400, "status " + r.status + " (expected a refusal)");
          need(L.codeOf(r.text) === code, "code " + L.codeOf(r.text) + " instead of " + code + ": " + redact(L.enOf(r.text)).slice(0, 160));
          return redact(L.enOf(r.text)).slice(0, 200);
        };
        // no CA
        let a = await start({ env: { BURITI_HF_BASE: srv.base } });
        try {
          await rec.step("without the CA: the server is refused with err_dl_certificate, and the message names the host", async () => {
            const d = await refusedAs(a, "user/good", "err_dl_certificate");
            need(d.includes("127.0.0.1"), "the host is not named");
            return d;
          });
          await rec.step("the web settings cannot add a trusted certificate (PUT /api/network with ca fields changes nothing)", async () => {
            const r = await a.json("PUT", "/api/network", { proxy_url: "", ca_file: pki.caFile, ca: fs.readFileSync(pki.caFile, "utf8"), BURITI_CA_FILE: pki.caFile });
            const g = await a.json("GET", "/api/network");
            need(g.j && g.j.ca && g.j.ca.count === 0, "ca.count is " + (g.j && g.j.ca && g.j.ca.count));
            await refusedAs(a, "user/good", "err_dl_certificate");
            return `PUT answered ${r.status}; ca.count stays 0 and the server is still refused`;
          });
        } finally { await closeApp(a); }
        // with the CA
        a = await start({ env: { BURITI_HF_BASE: srv.base, BURITI_CA_FILE: pki.caFile } });
        try {
          await rec.step("with BURITI_CA_FILE the same server is accepted: GET /api/network shows 1 certificate, lookup and download work", async () => {
            const g = await a.json("GET", "/api/network");
            need(g.j && g.j.ca && g.j.ca.count === 1 && !g.j.ca.error, "ca " + JSON.stringify(g.j && g.j.ca).replace(a.home, "~").slice(0, 160));
            const l = await lookup(a, "user/good");
            need(l.status === 200 && l.j.choices.length === 1, "lookup status " + l.status + " " + redact(l.text).slice(0, 120));
            const j = await a.json("POST", "/api/hf/download", { input: "user/good", file: "good-Q4.gguf" });
            need(j.status === 200, "refused: " + (L.codeOf(j.text) || ""));
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "done", "state " + p.state + " " + redact(L.enOf(p.message || "")).slice(0, 150));
            need(L.fileSha(path.join(a.models, "good-Q4.gguf")) === sha256Hex(good), "SHA-256 differs");
            need(srv.stats.resolve_requests >= 1, "the server saw no download over TLS");
            return `${good.length} bytes over TLS, SHA-256 equal`;
          });
          await rec.step("SHA-256 refusal over TLS: a tampered file of the same size ends in err_sha, nothing is kept", async () => {
            const j = await a.json("POST", "/api/hf/download", { input: "user/tampered", file: "tampered-Q4.gguf" });
            need(j.status === 200, "refused early: " + (L.codeOf(j.text) || ""));
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "error" && L.codeOf(p.message) === "err_sha", "state " + p.state + " code " + L.codeOf(p.message));
            const left = L.listDir(a.models).filter((x) => x.startsWith("tampered"));
            need(left.length === 0, "files left: " + left.join(","));
            return "err_sha, the file was discarded";
          });
          await rec.step("a file longer than announced ends in err_dl_size and is discarded", async () => {
            const j = await a.json("POST", "/api/hf/download", { input: "user/long", file: "long-Q4.gguf" });
            need(j.status === 200, "refused early");
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "error" && L.codeOf(p.message) === "err_dl_size", "state " + p.state + " code " + L.codeOf(p.message));
            need(!L.listDir(a.models).some((x) => x.startsWith("long")), "a file was left");
          });
          await rec.step("a file shorter than announced fails, keeps only the .part (resumable) and never shows a model", async () => {
            const j = await a.json("POST", "/api/hf/download", { input: "user/short", file: "short-Q4.gguf" });
            need(j.status === 200, "refused early");
            const p = await L.waitDownload(a, j.j.id, { timeoutMs: 120000 });
            need(p.state === "error", "state " + p.state);
            const left = L.listDir(a.models).filter((x) => x.startsWith("short"));
            need(!left.includes("short-Q4.gguf"), "the final file exists: " + left.join(","));
            const ml = await a.json("GET", "/api/models");
            need(!ml.j.models.some((m) => /^short/.test(m.name)), "the half file is listed as a model");
            return `code ${L.codeOf(p.message)}; left: ${left.join(",") || "nothing"}`;
          });
        } finally { await closeApp(a); }
        // another CA, wrong name, self-signed
        a = await start({ env: { BURITI_HF_BASE: srv.base, BURITI_CA_FILE: pki.otherCaFile } });
        try { await rec.step("with an UNRELATED CA the server is still refused (err_dl_certificate)", () => refusedAs(a, "user/good", "err_dl_certificate")); } finally { await closeApp(a); }
        a = await start({ env: { BURITI_HF_BASE: srvWrong.base, BURITI_CA_FILE: pki.caFile } });
        try { await rec.step("a certificate signed by the right CA but for another name is refused (err_dl_certificate)", () => refusedAs(a, "user/good", "err_dl_certificate")); } finally { await closeApp(a); }
        a = await start({ env: { BURITI_HF_BASE: srvSelf.base, BURITI_CA_FILE: pki.caFile } });
        try { await rec.step("a self-signed certificate is refused even with the CA loaded (err_dl_certificate)", () => refusedAs(a, "user/good", "err_dl_certificate")); } finally { await closeApp(a); }
        // a broken CA file
        const junk = path.join(mk("net-junk"), "junk.pem");
        fs.writeFileSync(junk, "this is not a certificate\n");
        a = await start({ env: { BURITI_HF_BASE: srv.base, BURITI_CA_FILE: junk } });
        try {
          await rec.step("a BURITI_CA_FILE that is not a certificate: the program starts, shows a coded error in GET /api/network and downloads stay as safe as before", async () => {
            const g = await a.json("GET", "/api/network");
            need(g.j && g.j.ca && g.j.ca.count === 0 && g.j.ca.error, "ca " + JSON.stringify(g.j && g.j.ca).slice(0, 120));
            const c = L.codeOf(g.j.ca.error);
            need(c === "err_ca_invalid" || c === "err_ca_empty", "code " + c);
            await refusedAs(a, "user/good", "err_dl_certificate");
            return "ca error " + c;
          });
        } finally { await closeApp(a); }
      }
    }

    // ------------------------------------------------------------------------------------------------ classify
    if (want("classify")) {
      const rec = sec("classify", "D147: the kind of failure of a download path, against servers and proxies of ours that fail in each way");
      const rows = [];
      R.sections.classify.rows = rows;
      const mis = own(await L.misbehaving());
      const lookup = (a, mode) => a.json("POST", "/api/hf/lookup", { input: "user/" + mode }, { timeoutMs: 150000 });
      const a = await start({ env: { BURITI_HF_BASE: mis.base } });
      try {
        for (const [mode, , expected, why] of CLASSIFY_CASES) {
          await rec.step(`${mode}: ${why} -> ${expected}`, async () => {
            const r = await lookup(a, mode);
            const code = L.codeOf(r.text);
            rows.push({ case: mode, expected, observed: code || ("status " + r.status), via: "server" });
            need(r.status === 400, "status " + r.status);
            need(code === expected, `observed ${code}, expected ${expected}: ${redact(L.enOf(r.text)).slice(0, 160)}`);
            return code;
          });
        }
        // the stall (timeout) runs at the end and in parallel with the proxy cases that also wait
        const stallP = opts.skipStall ? null : lookup(a, "stall");
        if (stallP) stallP.catch(() => {});
        const closedPort = await L.freePort();
        const deny = own(await L.proxy({ mode: "always-407" }));
        const stallProxy = own(await L.proxy({ mode: "stall" }));
        for (const [name, proxyUrl, expected, why] of [
          ["proxy-closed-port", `http://127.0.0.1:${closedPort}`, "err_dl_proxy", "the configured proxy is not listening"],
          ["proxy-407", deny.url, "err_dl_proxy", "the proxy answers 407"],
          ["proxy-unresolvable-name", "http://no-such-proxy-host.buriti-test.invalid:3128", "err_dl_dns", "the proxy host name does not resolve"],
        ]) {
          await rec.step(`${name}: ${why} -> ${expected}`, async () => {
            await a.json("PUT", "/api/network", { proxy_url: proxyUrl, no_proxy: "" });
            const r = await lookup(a, "ok");
            const code = L.codeOf(r.text);
            rows.push({ case: name, expected, observed: code || ("status " + r.status), via: "proxy setting" });
            need(code === expected, `observed ${code || "status " + r.status}, expected ${expected}: ${redact(L.enOf(r.text)).slice(0, 180)}`);
            return code;
          });
        }
        if (stallP) {
          await rec.step("stall: the server accepts and never answers -> err_dl_timeout (read timeout of the Hugging Face client, 60 s)", async () => {
            const t0 = Date.now();
            const r = await stallP;
            const code = L.codeOf(r.text);
            rows.push({ case: "stall", expected: "err_dl_timeout", observed: code || ("status " + r.status), via: "server", seconds: Math.round((Date.now() - t0) / 1000) });
            need(code === "err_dl_timeout", `observed ${code || "status " + r.status}: ${redact(L.enOf(r.text)).slice(0, 160)}`);
            return `${code} after ${Math.round((Date.now() - t0) / 1000)} s`;
          });
          await rec.step("proxy-stall: a proxy that accepts and says nothing -> err_dl_timeout", async () => {
            await a.json("PUT", "/api/network", { proxy_url: stallProxy.url, no_proxy: "" });
            const t0 = Date.now();
            const r = await lookup(a, "ok");
            const code = L.codeOf(r.text);
            rows.push({ case: "proxy-stall", expected: "err_dl_timeout", observed: code || ("status " + r.status), via: "proxy setting", seconds: Math.round((Date.now() - t0) / 1000) });
            need(code === "err_dl_timeout", `observed ${code || "status " + r.status}: ${redact(L.enOf(r.text)).slice(0, 160)}`);
            return `${code} after ${Math.round((Date.now() - t0) / 1000)} s`;
          });
        } else rec.skip("stall and proxy-stall (err_dl_timeout)", "--skip-stall");
        await rec.step("each coded message names the host and carries a hint (the allow list or the setting to check)", async () => {
          await a.json("PUT", "/api/network", { proxy_url: "" });
          const r = await lookup(a, "blocked-html");
          const en = L.enOf(r.text);
          need(en.includes("127.0.0.1"), "the host is not in: " + en.slice(0, 120));
          need(/huggingface\.co/.test(en), "the allow list is not in the message: " + en.slice(0, 200));
          return redact(en).slice(0, 220);
        });
      } finally { await closeApp(a); }
      rec.note("certificate (kind 1 of 5)", "covered by the `tls` section (untrusted CA, wrong name, self-signed)");
    }

    // ------------------------------------------------------------------------------------------------ split / resume / free space
    if (want("split")) {
      const rec = sec("split", "a real small split download, kill -9 in the middle and resume, the free-space refusal, the first shard visible last");
      const snapshotModels = (dir) => L.listDir(dir);
      // (a) the real Hugging Face
      if (opts.skipReal) rec.skip("real split download (ngxson/tinyllama_split_test)", "--skip-real");
      else {
        let listing = null;
        try {
          const r = await fetch(`https://huggingface.co/api/models/${REAL_REPO}?blobs=true`, { signal: AbortSignal.timeout(30000) });
          listing = await r.json();
        } catch (e) { rec.note("real split download (" + REAL_REPO + ")", "Hugging Face is not reachable from this machine: " + redact(e.message).slice(0, 120)); }
        if (listing) {
          const a = await start({ env: {} });
          try {
            await rec.step("real split model: lookup shows 3 shards that can be verified; the download finishes and the files add up", async () => {
              const shards = listing.siblings.filter((s) => /-0000\d-of-00003\.gguf$/.test(s.rfilename)).sort((x, y) => (x.rfilename < y.rfilename ? -1 : 1));
              need(shards.length === 3 && shards.every((s) => s.lfs && /^[0-9a-f]{64}$/.test(s.lfs.sha256)), "the Hub listing has no 3 shards with a SHA-256");
              const total = shards.reduce((n, s) => n + s.lfs.size, 0);
              const l = await a.json("POST", "/api/hf/lookup", { input: REAL_REPO }, { timeoutMs: 60000 });
              need(l.status === 200, "lookup status " + l.status + " " + redact(l.text).slice(0, 140));
              const c = l.j.choices.find((x) => x.id === shards[0].rfilename);
              need(c && c.parts === 3 && c.verifiable === true && c.size === total, "choice " + JSON.stringify(c));
              const j = await a.json("POST", "/api/hf/download", { input: REAL_REPO, file: shards[0].rfilename });
              need(j.status === 200, "download status " + j.status + " " + redact(j.text).slice(0, 140));
              let sawFinalWhilePart = null, polls = 0;
              const names = shards.map((s) => s.rfilename);
              const timer = setInterval(() => {
                const ls = snapshotModels(a.models);
                polls++;
                if (ls.includes(names[0]) && ls.some((x) => x.endsWith(".part"))) sawFinalWhilePart = ls.join(",");
              }, 15);
              let p;
              try { p = await L.waitDownload(a, j.j.id, { timeoutMs: 240000 }); } finally { clearInterval(timer); }
              need(p.state === "done", "state " + p.state + " " + redact(L.enOf(p.message || "")).slice(0, 160));
              need(!sawFinalWhilePart, "the first shard was visible while a .part existed: " + sawFinalWhilePart);
              for (const s of shards) {
                const f = path.join(a.models, s.rfilename);
                need(fs.existsSync(f) && fs.statSync(f).size === s.lfs.size, s.rfilename + ": missing or wrong size");
                need(L.fileSha(f) === s.lfs.sha256, s.rfilename + ": SHA-256 differs from the Hub listing");
              }
              need(!L.listDir(a.models).some((x) => x.endsWith(".part")), "a .part was left");
              const ml = await a.json("GET", "/api/models");
              const m = ml.j.models.find((x) => x.name === names[0]);
              need(m && m.parts === 3 && m.size === total, "the model list: " + JSON.stringify(m));
              need(m.source && m.source.repo === REAL_REPO, "no provenance note");
              R.sections.split.facts.real = { repo: REAL_REPO, parts: 3, total_bytes: total, listing_polls_of_the_folder: polls, note: "polling every 15 ms; with a fast link the window between the first rename and the last is tiny (the throttled local server below is the stronger check)" };
              return `3 shards, ${total} bytes, SHA-256 of each equals the Hub listing, listed once with parts 3`;
            });
          } finally { await closeApp(a); }
        }
      }

      // (b) local, throttled: kill -9 in the middle, restart, resume
      const shardSize = 12 << 20;
      const parts = [1, 2, 3].map((i) => L.makeData(shardSize, 40 + i));
      const names = [1, 2, 3].map((i) => `kill-Q4-0000${i}-of-00003.gguf`);
      const hf = own(await L.fakeHf({ "user/kill": { files: names.map((n, i) => ({ path: n, data: parts[i] })) } }, { throttle: { chunk: 256 << 10, delayMs: 40 } }));
      const home = mk("net-kill-home"), prof = mk("net-kill-prof");
      const total = shardSize * 3;
      let a = await start({ home, prof, env: { BURITI_HF_BASE: hf.base } });
      let partAfterKill = null, killedAt = null, activeShard = null;
      try {
        await rec.step("start a local 3-shard download, then kill -9 the program in the middle of a shard", async () => {
          const j = await a.json("POST", "/api/hf/download", { input: "user/kill", file: names[0] });
          need(j.status === 200, "refused: " + (L.codeOf(j.text) || redact(j.text).slice(0, 100)));
          let listedMid = false;
          const t0 = Date.now();
          for (;;) {
            const d = await a.json("GET", "/api/downloads");
            const p = d.j && d.j.find((x) => x.id === j.j.id);
            const ml = await a.json("GET", "/api/models");
            if (ml.j && ml.j.models.some((m) => m.name === names[0])) listedMid = true;
            if (p && p.state === "error") throw new Error("failed early: " + L.codeOf(p.message));
            if (p && p.done >= total * 0.45) { killedAt = p.done; break; }
            if (Date.now() - t0 > 120000) throw new Error("the download did not reach 45% in 120 s");
            await sleep(60);
          }
          const ex = await a.kill9();
          need(ex && (ex.signal === "SIGKILL" || ex.code !== 0), "the program did not die from the kill: " + JSON.stringify(ex));
          need(!listedMid, "the model was listed while the download ran");
          const ls = L.listDir(a.models);
          const partials = ls.filter((x) => x.endsWith(".part"));
          need(partials.length >= 1, "no .part file after the kill: " + ls.join(","));
          need(!ls.includes(names[0]), "the first shard has its final name after a kill in the middle");
          const inProgress = partials.map((p) => ({ p, size: fs.statSync(path.join(a.models, p)).size })).filter((x) => x.size < shardSize).sort((x, y) => y.size - x.size)[0];
          need(inProgress, "no partially written shard: " + JSON.stringify(partials));
          activeShard = inProgress.p.replace(/\.part$/, "");
          partAfterKill = inProgress.size;
          R.sections.split.facts.kill = { signal: ex.signal, code: ex.code, progress_at_kill_bytes: killedAt, of_total_bytes: total, part_bytes_after_kill: partAfterKill, part_names: partials.length };
          return `killed at ~${killedAt} of ${total} bytes; ${partials.length} .part file(s); the shard in progress had ${partAfterKill} of ${shardSize} bytes; the model was never listed`;
        });
      } catch (e) { await a.kill9(); throw e; }
      // restart with the same data folder and resume
      if (partAfterKill === null) rec.skip("restart and resume", "the kill step did not complete");
      else {
        const b = await start({ home, prof, env: { BURITI_HF_BASE: hf.base } });
        try {
          await rec.step("after the restart the same request resumes with an HTTP Range from the .part size, not from zero, and finishes", async () => {
            hf.log.length = 0;
            const before = hf.stats.bytes_sent;
            const j = await b.json("POST", "/api/hf/download", { input: "user/kill", file: names[0] });
            need(j.status === 200, "refused after the restart: " + (L.codeOf(j.text) || redact(j.text).slice(0, 100)));
            const reads = [];
            let listedMid = false, finalWhilePart = null;
            const timer = setInterval(() => {
              const ls = L.listDir(b.models);
              if (ls.includes(names[0]) && ls.some((x) => x.endsWith(".part"))) finalWhilePart = ls.join(",");
            }, 20);
            let p;
            try {
              p = await L.waitDownload(b, j.j.id, { timeoutMs: 240000, pollMs: 80, onPoll: (x) => { reads.push(x.done); } });
              // the model list is read once during the job too
            } finally { clearInterval(timer); }
            void listedMid;
            need(p.state === "done", "state " + p.state + " " + redact(L.enOf(p.message || "")).slice(0, 150));
            need(!finalWhilePart, "the first shard had its final name while a .part existed: " + finalWhilePart);
            const ranged = hf.log.filter((x) => x.range && x.start !== undefined);
            const mine = ranged.find((x) => decodeURIComponent(x.url).endsWith("/" + activeShard));
            need(mine, "the server saw no Range request for the shard that was in progress (" + activeShard + "): " + JSON.stringify(hf.log.map((x) => [x.url && x.url.split("/").pop(), x.range])));
            need(mine.start === partAfterKill, `the Range started at ${mine.start}, but the .part had ${partAfterKill} bytes`);
            const sent = hf.stats.bytes_sent - before;
            need(sent < total - partAfterKill + 1 && sent < total, `the server sent ${sent} bytes after the restart, not less than the whole`);
            for (let i = 0; i < 3; i++) {
              const f = path.join(b.models, names[i]);
              need(fs.existsSync(f) && fs.statSync(f).size === shardSize, names[i] + ": missing or wrong size");
              need(L.fileSha(f) === sha256Hex(parts[i]), names[i] + ": SHA-256 differs");
            }
            need(!L.listDir(b.models).some((x) => x.endsWith(".part")), "a .part was left");
            const sum = [0, 1, 2].reduce((n, i) => n + fs.statSync(path.join(b.models, names[i])).size, 0);
            need(sum === total, "the files add up to " + sum + ", not " + total);
            const ml = await b.json("GET", "/api/models");
            need(ml.j.models.some((m) => m.name === names[0] && m.parts === 3 && m.size === total), "the finished model is not listed as 3 parts");
            R.sections.split.facts.resume = { range_start: mine.start, part_bytes_before: partAfterKill, bytes_sent_after_restart: sent, total_bytes: total, first_progress_reads: reads.slice(0, 5), shards_not_requested_again: 3 - new Set(hf.log.filter((x) => /resolve/.test(x.url || "")).map((x) => x.url)).size };
            return `Range from ${mine.start} (= the .part size); the server sent ${sent} of ${total} bytes after the restart; 3 files add up to ${sum}; SHA-256 of each equal`;
          });
        } finally { await closeApp(b); }
      }

      // (c) free space
      {
        const home2 = mk("net-space-home");
        const hugeSha = crypto.createHash("sha256").update("fake").digest("hex");
        const hf2 = own(await L.fakeHf({ "user/huge": { files: [{ path: "huge-Q4.gguf", size: 3 * 2 ** 40, sha256: hugeSha }] } }));
        const c = await start({ home: home2, env: { BURITI_HF_BASE: hf2.base } });
        try {
          await rec.step("free space: a listing of 3 TiB is refused with err_quant_no_space before any byte is written", async () => {
            const j = await c.json("POST", "/api/hf/download", { input: "user/huge", file: "huge-Q4.gguf" });
            need(j.status === 400, "status " + j.status);
            need(L.codeOf(j.text) === "err_quant_no_space", "code " + L.codeOf(j.text) + ": " + redact(L.enOf(j.text)).slice(0, 140));
            need(L.listDir(c.models).length === 0 && hf2.stats.resolve_requests === 0, "something was written or requested: " + L.listDir(c.models).join(","));
            const d = await c.json("GET", "/api/downloads");
            need(!(d.j || []).some((x) => x.id === "hf:huge-Q4.gguf"), "a job was created");
            return redact(L.enOf(j.text)).slice(0, 160);
          });
          const bigName = "free space: the 111 GB catalog entry is refused with err_quant_no_space (the way it was checked on Windows, D141)";
          // A runner with a big disk (the ARM64 one has about 113 GB free) can hold the entry, so the refusal cannot be shown: that is a limit
          // of the lab, not a fault of the program, and it is reported as NOT RUN (the 3 TiB step above covers the same refusal).
          const catAll = await c.json("GET", "/api/catalog");
          const bigPre = catAll.status === 200 && Array.isArray(catAll.j.entries) ? catAll.j.entries.filter((e) => e.size > 100e9).sort((x, y) => x.size - y.size)[0] : null;
          let freePre = null;
          try { const s = fs.statfsSync(c.home); freePre = Number(s.bavail) * Number(s.bsize); } catch (_) {}
          if (bigPre && freePre !== null && freePre > bigPre.size) rec.skip(bigName, `this machine has ${Math.round(freePre / 1e9)} GB free, more than the ${Math.round(bigPre.size / 1e9)} GB entry needs: the refusal cannot be shown here (the 3 TiB listing step covers the same refusal)`);
          else await rec.step(bigName, async () => {
            const cat = await c.json("GET", "/api/catalog");
            need(cat.status === 200 && Array.isArray(cat.j.entries), "catalog status " + cat.status);
            const big = cat.j.entries.filter((e) => e.size > 100e9).sort((x, y) => x.size - y.size)[0];
            need(big, "no catalog entry above 100 GB");
            let free = freePre;
            const j = await c.json("POST", "/api/catalog/download", { id: big.id });
            need(j.status === 400, "status " + j.status + " " + redact(j.text).slice(0, 100));
            need(L.codeOf(j.text) === "err_quant_no_space", "code " + L.codeOf(j.text));
            need(!L.listDir(c.models).some((x) => x.endsWith(".part")), "a .part was created");
            R.sections.split.facts.free_space = { entry: big.id, entry_bytes: big.size, free_bytes_seen_by_node: free };
            return `${big.id} (${Math.round(big.size / 1e9)} GB): ${redact(L.enOf(j.text)).slice(0, 120)}`;
          });
        } finally { await closeApp(c); }
        rec.note("free-space refusal on a tiny tmpfs or a quota", "a mount needs privileges; the refusal logic is covered through a 3 TiB listing and the 111 GB entry instead");
      }
    }
  } catch (e) {
    R.notes.push("unexpected error: " + redact((e && e.stack) || e).slice(0, 500));
  }
  return finish(R, out, temps, servers, apps, redact);
}

async function finish(R, out, temps, servers, apps, redact) {
  for (const a of apps) { try { await a.stop(); } catch (_) {} }
  for (const s of servers) { try { await s.close(); } catch (_) {} }
  for (const d of temps) L.rmrf(d);
  let passed = 0, failed = 0, skipped = 0;
  for (const s of Object.values(R.sections)) for (const x of s.steps) { if (x.ok === true) passed++; else if (x.ok === false) failed++; else skipped++; }
  R.summary = { passed, failed, skipped };
  R.notes.push("One run on a shared runner: timings are noisy and are NOT a speed claim. The tokens, the proxy password and every temporary path are redacted. The certificates are throw-away (2 days) and exist only on the runner.");
  const body = redact(JSON.stringify(R, null, 1));
  fs.writeFileSync(path.join(out, "network.json"), body + "\n");
  return R;
}

async function main() {
  const exe = arg("bin", process.env.BURITI_BIN || path.join("target", "release", process.platform === "win32" ? "buriti.exe" : "buriti"));
  const R = await run({ exe, out: arg("out", process.env.BURITI_CI_OUT || "ci-out"), only: arg("only", ""), skipReal: flag("skip-real"), skipStall: flag("skip-stall") });
  console.log(JSON.stringify({ binary: R.binary, summary: R.summary }));
  for (const [name, s] of Object.entries(R.sections)) {
    console.log("== " + name);
    for (const x of s.steps) console.log((x.ok === true ? "PASS " : x.ok === false ? "FAIL " : "SKIP ") + x.name + (x.detail ? "  " + x.detail : ""));
  }
  for (const n of R.notes) console.log("note: " + n);
  process.exit(R.summary && R.summary.failed ? 1 : 0);
}

if (require.main === module) main().catch((e) => { console.error("net-validate failed: " + e.message); process.exit(1); });
module.exports = { run, SCHEMA, CLASSIFY_CASES, REAL_REPO };
