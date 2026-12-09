// node --test tools/netlab.test.js  (D162). Tests of the lab itself, with a node client in place of the program: if the lab lies (a proxy that does
// not count, a CA that is not private, a fake server that ignores Range), the validate-network checks mean nothing, so the lab has its own tests.
// The "teeth" tests show that the assertions used by net-validate.js FAIL for a client that ignores the proxy or trusts everything.
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const http = require("http");
const https = require("https");
const net = require("net");
const fs = require("fs");
const path = require("path");
const L = require("./netlab.js");
const V = require("./net-validate.js");
const FR = require("./firstrun-validate.js");

const get = (url, o = {}) => new Promise((res, rej) => {
  const lib = url.startsWith("https") ? https : http;
  const r = lib.get(url, o, (resp) => { const c = []; resp.on("data", (d) => c.push(d)); resp.on("end", () => res({ status: resp.statusCode, headers: resp.headers, body: Buffer.concat(c) })); });
  r.on("error", rej);
});
// a client that goes through an HTTP proxy the way the program does for http:// targets (absolute-URI request line)
const viaProxy = (proxyUrl, target, headers = {}) => { const p = new URL(proxyUrl); return get(`http://${p.host}${""}`, { path: target, headers: { host: new URL(target).host, ...headers } }); };

test("makeData is deterministic and seed dependent", () => {
  assert.ok(L.makeData(1000, 1).equals(L.makeData(1000, 1)));
  assert.ok(!L.makeData(1000, 1).equals(L.makeData(1000, 2)));
  assert.strictEqual(L.makeData(5, 3).length, 5);
});

test("fakeHf: listing with the hash of the real data, resolve with Range, tampered bytes keep the real hash", async () => {
  const data = L.makeData(100000, 5);
  const bad = Buffer.from(data); bad[10] ^= 1;
  const hf = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data }, { path: "t.gguf", data, serve: bad }] } });
  try {
    const l = JSON.parse((await get(hf.base + "/api/models/u/r?blobs=true")).body);
    const a = l.siblings.find((s) => s.rfilename === "a.gguf");
    assert.strictEqual(a.lfs.sha256, L.sha256Hex(data));
    assert.strictEqual(a.size, 100000);
    const full = await get(`${hf.base}/u/r/resolve/${l.sha}/a.gguf`);
    assert.ok(full.body.equals(data) && full.status === 200);
    const part = await get(`${hf.base}/u/r/resolve/${l.sha}/a.gguf`, { headers: { range: "bytes=60000-" } });
    assert.strictEqual(part.status, 206);
    assert.strictEqual(part.headers["content-range"], "bytes 60000-99999/100000");
    assert.ok(part.body.equals(data.subarray(60000)));
    assert.strictEqual(hf.stats.ranged_requests, 1);
    assert.strictEqual(hf.log.filter((x) => x.range).at(-1).start, 60000);
    const t = await get(`${hf.base}/u/r/resolve/${l.sha}/t.gguf`);
    assert.ok(!t.body.equals(data) && t.body.length === data.length);
    assert.strictEqual(l.siblings.find((s) => s.rfilename === "t.gguf").lfs.sha256, L.sha256Hex(data), "the listing keeps the hash of the REAL data");
  } finally { await hf.close(); }
});

test("proxy: counts the requests and the bytes that pass; a client that goes direct leaves it at zero (teeth)", async () => {
  const data = L.makeData(300000, 6);
  const hf = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data }] } });
  const px = await L.proxy();
  try {
    const url = `${hf.base}/u/r/resolve/x/a.gguf`;
    const r = await viaProxy(px.url, url);
    assert.ok(r.status === 200 && r.body.equals(data));
    assert.ok(px.stats.requests === 1 && px.stats.bytes_to_client >= data.length, JSON.stringify(px.stats));
    assert.strictEqual(px.log[0].kind, "http");
    assert.ok(px.log[0].target.endsWith("/u/r/resolve/x/a.gguf"));
    // teeth: the checks of net-validate ("the proxy saw requests and carried at least the file") must FAIL for a direct client
    px.reset();
    const d = await get(url);
    assert.ok(d.body.equals(data));
    const throughProxyCheck = () => { assert.ok(px.log.some((x) => x.kind === "http" && /\/resolve\//.test(x.target)), "the proxy did not see the file request"); assert.ok(px.stats.bytes_to_client >= data.length, "not carried"); };
    assert.throws(throughProxyCheck, /did not see|not carried/);
  } finally { await hf.close(); await px.close(); }
});

test("proxy: CONNECT tunnels bytes and counts them; refuse-connect and always-407 modes", async () => {
  const hf = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data: L.makeData(200000, 7) }] } });
  const px = await L.proxy();
  const rf = await L.proxy({ mode: "refuse-connect" });
  const d407 = await L.proxy({ mode: "always-407" });
  const connect = (p, target) => new Promise((res) => {
    const s = net.connect(p.port, "127.0.0.1", () => s.write(`CONNECT ${target} HTTP/1.1\r\nHost: ${target}\r\n\r\n`));
    let buf = "";
    s.on("data", (d) => { buf += d; if (buf.includes("\r\n\r\n")) { res({ line: buf.split("\r\n")[0], sock: s }); } });
    s.on("close", () => res({ line: buf.split("\r\n")[0], sock: null }));
  });
  try {
    const c = await connect(px, `127.0.0.1:${hf.port}`);
    assert.match(c.line, /200/);
    const body = await new Promise((res) => { let b = Buffer.alloc(0); c.sock.on("data", (d) => (b = Buffer.concat([b, d]))); c.sock.on("end", () => res(b)); c.sock.write(`GET /u/r/resolve/x/a.gguf HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`); });
    assert.ok(body.length > 200000);
    assert.strictEqual(px.stats.tunnels, 1);
    assert.ok(px.stats.bytes_to_client >= 200000 && px.stats.bytes_to_server > 0);
    assert.strictEqual(px.log[0].target, `127.0.0.1:${hf.port}`);
    assert.match((await connect(rf, `127.0.0.1:${hf.port}`)).line, /403/);
    assert.match((await connect(d407, `127.0.0.1:${hf.port}`)).line, /407/);
  } finally { await hf.close(); await px.close(); await rf.close(); await d407.close(); }
});

test("proxy with Basic auth: 407 without it, 407 with a wrong one, the request goes through with the right one", async () => {
  const hf = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data: L.makeData(1000, 8) }] } });
  const px = await L.proxy({ auth: { user: "ana", pass: "pw" } });
  const url = `${hf.base}/u/r/resolve/x/a.gguf`;
  try {
    assert.strictEqual((await viaProxy(px.url, url)).status, 407);
    assert.strictEqual((await viaProxy(px.url, url, { "proxy-authorization": "Basic " + Buffer.from("ana:nope").toString("base64") })).status, 407);
    assert.strictEqual((await viaProxy(px.url, url, { "proxy-authorization": "Basic " + Buffer.from("ana:pw").toString("base64") })).status, 200);
    assert.deepStrictEqual(px.log.map((x) => [x.auth_sent, x.auth_ok]), [[false, false], [true, false], [true, true]]);
  } finally { await hf.close(); await px.close(); }
});

test("misbehaving: each repository name fails in its own way", async () => {
  const m = await L.misbehaving();
  try {
    const st = async (mode) => get(`${m.base}/api/models/u/${mode}?blobs=true`).then((r) => r.status);
    assert.strictEqual(await st("blocked-html"), 403);
    assert.strictEqual(await st("legal-451"), 451);
    assert.strictEqual(await st("proxy-407"), 407);
    assert.strictEqual(await st("server-500"), 500);
    assert.strictEqual(await st("json-403"), 403);
    const j = await get(`${m.base}/api/models/u/json-403`);
    assert.match(j.headers["content-type"], /json/);
    const h = await get(`${m.base}/api/models/u/blocked-html`);
    assert.match(h.headers["content-type"], /html/);
    await assert.rejects(get(`${m.base}/api/models/u/cut`)); // connection cut, no answer
  } finally { await m.close(); }
});

test("makePki: a private CA that signs a 127.0.0.1 certificate; wrong CA, wrong name and self-signed are refused (skipped without openssl)", async (t) => {
  if (!L.opensslVersion()) return t.skip("openssl is not installed");
  const pki = L.makePki(L.mkTemp("pkitest"));
  const good = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data: L.makeData(100, 1) }] } }, { tls: pki.server });
  const wrong = await L.fakeHf({}, { tls: pki.wrongName });
  const self = await L.fakeHf({}, { tls: pki.selfSigned });
  try {
    const ca = fs.readFileSync(pki.caFile);
    assert.strictEqual((await get(good.base + "/api/models/u/r", { ca })).status, 200);
    await assert.rejects(get(good.base + "/api/models/u/r"), /self.signed|unable to verify|issuer/i, "no CA: refused");
    await assert.rejects(get(good.base + "/api/models/u/r", { ca: fs.readFileSync(pki.otherCaFile) }), /self.signed|unable to verify|issuer/i, "another CA: refused");
    await assert.rejects(get(wrong.base + "/", { ca }), /altnames|hostname|Hostname|IP/i, "right CA, wrong name: refused");
    await assert.rejects(get(self.base + "/", { ca }), /self.signed|unable to verify|issuer/i, "self-signed: refused");
    assert.ok(/BEGIN CERTIFICATE/.test(fs.readFileSync(pki.caFile, "utf8")));
    // the CA is a CA and the server certificate is not (rustls refuses a CA used as a server certificate)
    const txt = require("child_process").execFileSync("openssl", ["x509", "-in", path.join(pki.dir, "server.pem"), "-noout", "-text"], { encoding: "utf8" });
    assert.match(txt, /CA:FALSE/);
    assert.match(txt, /IP Address:127\.0\.0\.1/);
  } finally { await good.close(); await wrong.close(); await self.close(); L.rmrf(pki.dir); }
});

test("fakeHf throttle and a client that disconnects: bytes sent stop early", async () => {
  const data = L.makeData(2 << 20, 9);
  const hf = await L.fakeHf({ "u/r": { files: [{ path: "a.gguf", data }] } }, { throttle: { chunk: 64 << 10, delayMs: 30 } });
  try {
    await new Promise((res) => { const r = http.get(`${hf.base}/u/r/resolve/x/a.gguf`, (resp) => { resp.once("data", () => { r.destroy(); setTimeout(res, 200); }); }); r.on("error", () => {}); });
    await L.sleep(300);
    assert.ok(hf.stats.bytes_sent < data.length / 2, "the server went on sending after the client left: " + hf.stats.bytes_sent);
  } finally { await hf.close(); }
});

test("codeOf and enOf read the coded errors of the program", () => {
  const e = JSON.stringify({ code: "err_sha", args: ["a"], en: "SHA-256 does not match" });
  assert.strictEqual(L.codeOf(e), "err_sha");
  assert.strictEqual(L.enOf(e), "SHA-256 does not match");
  assert.strictEqual(L.codeOf("plain"), null);
  assert.strictEqual(L.enOf("plain"), "plain");
});

test("the classification cases of net-validate name only codes the program has (D147)", () => {
  const known = new Set(["err_dl_blocked", "err_dl_proxy", "err_dl_dns", "err_dl_timeout", "err_dl_certificate", "err_dl_other", "err_hf_not_found", "err_hf_status", "err_hf_reply"]);
  for (const [name, how, code] of V.CLASSIFY_CASES) { assert.ok(known.has(code), code); assert.strictEqual(how, "server"); assert.ok(name); }
});

test("slope and the RSS judgement: a straight line, noise, and a growth that is flagged (teeth)", () => {
  assert.ok(Math.abs(FR.slope([0, 1, 2, 3], [10, 12, 14, 16]) - 2) < 1e-9);
  assert.strictEqual(FR.slope([1, 2], [1, 2]), null);
  const row = (r, m) => ({ requests: r, rss_mib: m });
  const flat = [row(0, 500), row(50, 540), row(100, 560), row(150, 559), row(200, 561), row(250, 560), row(300, 560)];
  assert.match(FR.judgeRss(flat).verdict, /no steady growth/);
  const leak = [row(0, 500), row(50, 540), row(100, 600), row(150, 660), row(200, 720), row(250, 780), row(300, 840)];
  const j = FR.judgeRss(leak);
  assert.match(j.verdict, /STEADY GROWTH/);
  assert.ok(j.slope_after_warmup_mib_per_100_requests > 100);
  assert.match(FR.judgeRss([row(0, 1)]).verdict, /not enough/);
  assert.ok(/noise/.test(j.label));
});

test("portBusyWarning reads the start-up warning the program prints (English since 2026-12-06) and the old Portuguese one", () => {
  const real = "Buriti is running. Data in: x\nOpen in the browser (opening automatically):\n  http://127.0.0.1:8422/#token=abc\n\nWarning: Port 8421 is busy; Buriti uses 8422. If an editor was set up with the old API URL, update it.\n\n";
  assert.equal(FR.portBusyWarning(real, 8421), true);
  assert.equal(FR.portBusyWarning("Aviso: a porta 8421 esta ocupada; usando 8422.\n", 8421), true, "the old wording still counts");
  // teeth: no warning at all, a warning about another port, and the URL line alone must not count
  assert.equal(FR.portBusyWarning("Buriti is running.\n  http://127.0.0.1:8421/#token=abc\n", 8421), false);
  assert.equal(FR.portBusyWarning("Warning: Port 8422 is busy; Buriti uses 8423.\n", 8421), false);
  assert.equal(FR.portBusyWarning("", 8421), false);
  // the check that failed on the three platforms of the 0.5.2 run looked for "Aviso" only
  assert.equal(/Aviso/.test(real), false, "the old check could not see this line");
});

// D185 follow-up: the anon/file split of the soak was empty in the CI report of 2026-12-07 because the parser's regex lost its backslashes.
// These texts are the real shapes of /proc/<pid>/status and /proc/<pid>/smaps_rollup (Linux 5.x/6.x).
test("memory split: /proc status and smaps_rollup are parsed (teeth: the old string regex matched nothing)", () => {
  const status = "Name:\tburiti\nVmRSS:\t  712344 kB\nRssAnon:\t  409600 kB\nRssFile:\t  302744 kB\nRssShmem:\t       0 kB\nThreads:\t9\n";
  assert.deepStrictEqual(FR.parseStatusSplit(status), { anon_mib: 400, file_mib: 295.6 });
  const roll = "55d0c4a00000-7ffd5f9ff000 ---p 00000000 00:00 0                          [rollup]\nRss:              712344 kB\nPss:              650000 kB\nPss_Dirty:        409000 kB\nPss_Anon:         409600 kB\nPss_File:         240000 kB\nPss_Shmem:             0 kB\nShared_Clean:      60000 kB\nAnonymous:        409600 kB\nSwap:                  0 kB\n";
  assert.deepStrictEqual(FR.parseSmapsRollup(roll), { smaps_rss_mib: 695.6, smaps_anon_mib: 400, smaps_file_mib: 234.4 });
  // an older kernel without Pss_Anon: Anonymous is used; without Pss_File the file figure is null (never a subtraction)
  assert.deepStrictEqual(FR.parseSmapsRollup("Rss:   2048 kB\nAnonymous:   1024 kB\n"), { smaps_rss_mib: 2, smaps_anon_mib: 1, smaps_file_mib: null });
  // nothing readable: nulls, no crash; a line without the kB unit and a key that only ends the same way are not trusted
  assert.deepStrictEqual(FR.parseSmapsRollup(""), { smaps_rss_mib: null, smaps_anon_mib: null, smaps_file_mib: null });
  assert.strictEqual(FR.kbLine("Rss: 12\n", "Rss"), null);
  assert.strictEqual(FR.kbLine("PrivateRss: 4096 kB\n", "Rss"), null);
  assert.strictEqual(FR.kbLine("Rss:\t4096 kB\n", "Rss"), 4);
});

test("memSplit of this process: Linux gives the numbers, macOS records null, nothing throws", () => {
  const m = FR.memSplit(process.pid);
  if (process.platform === "linux") {
    assert.ok(m.anon_mib > 0 && m.file_mib >= 0, JSON.stringify(m));
    assert.ok(m.smaps_rss_mib === null || m.smaps_rss_mib > 0, JSON.stringify(m)); // null on a kernel without smaps_rollup
  } else if (process.platform === "darwin") {
    assert.deepStrictEqual(m, { anon_mib: null, file_mib: null, smaps_rss_mib: null, smaps_anon_mib: null, smaps_file_mib: null });
  } else {
    assert.strictEqual(typeof m, "object");
  }
});
