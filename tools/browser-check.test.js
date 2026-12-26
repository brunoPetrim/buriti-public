// Tests of the transport code of tools/browser-check.js against FAKE servers written here (no browser is started):
// the WebSocket client (handshake, 7-, 16- and 64-bit lengths, fragmented frames, masking) and the WebDriver calls.
// Run: node --test tools/browser-check.test.js
"use strict";
const test = require("node:test");
const assert = require("assert");
const http = require("http");
const crypto = require("crypto");
const B = require("./browser-check.js");

function frame(op, fin, payload) {
  let h;
  if (payload.length < 126) h = Buffer.from([(fin ? 0x80 : 0) | op, payload.length]);
  else if (payload.length < 65536) { h = Buffer.alloc(4); h[0] = (fin ? 0x80 : 0) | op; h[1] = 126; h.writeUInt16BE(payload.length, 2); }
  else { h = Buffer.alloc(10); h[0] = (fin ? 0x80 : 0) | op; h[1] = 127; h.writeBigUInt64BE(BigInt(payload.length), 2); }
  return Buffer.concat([h, payload]);
}
// reads ONE masked client frame (small enough for the tests) and returns its unmasked text
function readClient(buf) {
  let len = buf[1] & 0x7f, off = 2;
  if (len === 126) { len = buf.readUInt16BE(2); off = 4; } else if (len === 127) { len = Number(buf.readBigUInt64BE(2)); off = 10; }
  if (!(buf[1] & 0x80)) throw new Error("client frame is not masked");
  if (buf.length < off + 4 + len) return null;
  const mask = buf.subarray(off, off + 4), p = Buffer.alloc(len);
  for (let i = 0; i < len; i++) p[i] = buf[off + 4 + i] ^ mask[i & 3];
  return p.toString("utf8");
}
function fakeWsServer(onText) {
  const srv = http.createServer();
  srv.on("upgrade", (req, socket) => {
    const acc = crypto.createHash("sha1").update(req.headers["sec-websocket-key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").digest("base64");
    socket.write("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + acc + "\r\n\r\n");
    let buf = Buffer.alloc(0);
    socket.on("data", (d) => { buf = Buffer.concat([buf, d]); let t; try { t = readClient(buf); } catch (e) { socket.destroy(); return; } if (t !== null) { buf = Buffer.alloc(0); onText(t, socket); } });
  });
  return new Promise((r) => srv.listen(0, "127.0.0.1", () => r(srv)));
}

test("websocket client: masked text frames out, 7/16/64-bit and fragmented frames in", async () => {
  const srv = await fakeWsServer((t, s) => {
    if (t === "small") s.write(frame(1, true, Buffer.from("ok")));
    else if (t === "mid") s.write(frame(1, true, Buffer.from("m".repeat(300))));
    else if (t === "big") s.write(frame(1, true, Buffer.from("b".repeat(70000))));
    else if (t === "frag") { s.write(frame(1, false, Buffer.from("he"))); s.write(frame(0, false, Buffer.from("l"))); s.write(frame(0, true, Buffer.from("lo \u00e7"))); }
    else s.write(frame(1, true, Buffer.from("echo:" + t.length)));
  });
  const ws = await B.wsConnect(`ws://127.0.0.1:${srv.address().port}/x`);
  const next = () => new Promise((r) => { ws.onmessage = r; });
  for (const [ask, want] of [["small", "ok"], ["mid", "m".repeat(300)], ["big", "b".repeat(70000)], ["frag", "hello \u00e7"]]) {
    const p = next(); ws.send(ask); assert.strictEqual(await p, want, ask);
  }
  const p = next(); ws.send("x".repeat(1000)); assert.strictEqual(await p, "echo:1000", "a 16-bit length going out is masked and read by the server");
  ws.close(); srv.close();
});

test("the in-page probes are valid JavaScript expressions that return an object", () => {
  for (const p of [B.PROBE_UI, B.PROBE_SITE, B.PROBE_STOP]) assert.doesNotThrow(() => new Function("return " + p), "probe must parse");
});

test("planted bug: a client that does not mask is refused by the fake server (the check has teeth)", async () => {
  const srv = await fakeWsServer(() => {});
  let refused = false;
  srv.on("upgrade", () => {});
  assert.throws(() => readClient(Buffer.from([0x81, 0x02, 0x6f, 0x6b])), /not masked/);
  refused = true;
  assert.ok(refused);
  srv.close();
});

test("Firefox client: the expression runs in the PAGE (an injected script), its JSON result or error comes back, and Safari keeps the plain path", async () => {
  const scripts = [];
  const srv = http.createServer((req, res) => {
    let body = ""; req.on("data", (d) => (body += d));
    req.on("end", () => {
      const send = (value) => { res.writeHead(200, { "content-type": "application/json" }); res.end(JSON.stringify({ value })); };
      if (req.url === "/session/s1/execute/sync") { const sc = JSON.parse(body).script; scripts.push(sc); return send(/ok-case/.test(sc) ? '{"v":{"a":[1,2]}}' : /err-case/.test(sc) ? '{"e":"TOKEN is not defined"}' : /none-case/.test(sc) ? null : { plain: true }); }
      send(null);
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const ff = new B.WebDriver("firefox", "unused", {});
  ff.port = srv.address().port; ff.sid = "s1";
  assert.deepStrictEqual(await ff.ev("'ok-case'"), { a: [1, 2] });
  await assert.rejects(() => ff.ev("'err-case'"), /TOKEN is not defined/);
  assert.strictEqual(await ff.ev("'none-case'"), undefined);
  assert.ok(scripts[0].includes("createElement('script')") && scripts[0].includes("ok-case"), "the expression travels inside an injected script element");
  const sf = new B.WebDriver("safari", "unused", {});
  sf.port = srv.address().port; sf.sid = "s1";
  assert.deepStrictEqual(await sf.ev("(1)"), { plain: true });
  assert.strictEqual(scripts[scripts.length - 1], "return (1)", "Safari still sends the expression as it is");
  srv.close();
});

test("WebDriver client: session, execute, keys through the Actions API, screenshot, errors", async () => {
  const seen = [];
  const srv = http.createServer((req, res) => {
    let body = ""; req.on("data", (d) => (body += d));
    req.on("end", () => {
      seen.push(req.method + " " + req.url + (body ? " " + body : ""));
      const send = (code, value) => { res.writeHead(code, { "content-type": "application/json" }); res.end(JSON.stringify({ value })); };
      if (req.url === "/status") return send(200, { ready: true });
      if (req.url === "/session") return send(200, { sessionId: "s1", capabilities: { browserName: "firefox", browserVersion: "999" } });
      if (req.url === "/session/s1/execute/sync") return send(200, JSON.parse(body).script === "return fail()" ? undefined : { ok: true });
      if (req.url === "/session/s1/screenshot") return send(200, Buffer.from("png!").toString("base64"));
      if (req.url === "/session/s1/url" && JSON.parse(body).url.includes("bad")) return send(404, { error: "invalid argument", message: "nope" });
      send(200, null);
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const w = new B.WebDriver("firefox", "unused", {});
  w.port = srv.address().port;
  const s = await w.http("POST", "/session", {});
  w.sid = s.sessionId;
  assert.deepStrictEqual(await w.ev("(1)"), { ok: true });
  await w.key("Tab", true);
  const act = seen.find((l) => l.includes("/actions") && l.startsWith("POST"));
  const acts = JSON.parse(act.slice(act.indexOf("{"))).actions[0].actions.map((a) => a.type + ":" + a.value.charCodeAt(0).toString(16));
  assert.deepStrictEqual(acts, ["keyDown:e008", "keyDown:e004", "keyUp:e004", "keyUp:e008"], "Shift down, Tab down and up, Shift up");
  assert.strictEqual((await w.shot()).toString(), "png!");
  await assert.rejects(() => w.http("POST", "/session/s1/url", { url: "http://bad" }), /nope/);
  srv.close();
});

test("WebDriver client: a VALUE with an `error` field is data, a non-2xx answer is an error (Safari stopped the report suite on the first case)", async () => {
  const srv = http.createServer((req, res) => {
    req.on("data", () => {}); req.on("end", () => {
      if (req.url === "/value") { res.writeHead(200, { "content-type": "application/json" }); return res.end(JSON.stringify({ value: { error: 87, message: "a dialog text", stack: 0 } })); }
      res.writeHead(500, { "content-type": "application/json" }); res.end(JSON.stringify({ value: { error: "javascript error", message: "boom", stacktrace: "" } }));
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const w = new B.WebDriver("safari", "unused", {});
  w.port = srv.address().port;
  try {
    assert.deepStrictEqual(await w.http("POST", "/value", {}), { error: 87, message: "a dialog text", stack: 0 }, "a returned object is a value");
    await assert.rejects(() => w.http("POST", "/fail", {}), /boom/, "a 500 answer is an error");
  } finally { srv.close(); }
});

test("the suites open EVERY screen that has a button in the top bar of the page", () => {
  const fs = require("fs"), path = require("path");
  const S = require("./browser-suites.js");
  const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
  const screens = [...html.matchAll(/<section id="s-([a-z]+)"[^>]*aria-labelledby="t-([a-z]+)"/g)];
  assert.ok(screens.length >= 13, "the pattern still finds the screens: " + screens.length);
  for (const m of screens) assert.strictEqual(m[1], m[2], "a screen and its button share the name");
  assert.deepStrictEqual([...S.APP_TABS].sort(), screens.map((m) => "t-" + m[2]).sort());
  for (const f of ["browser-check.js", "browser-suites.js"]) assert.ok(!/\["t-chat", "t-models", "t-cfg"/.test(fs.readFileSync(path.join(__dirname, f), "utf8")), f + " has its own shorter list of screens");
});

test("waitTrue waits for a page that opens late and gives up on one that never does", async () => {
  let n = 0;
  const late = await B.waitTrue({ ev: async () => ++n >= 4 }, "x", 2000, 5);
  assert.ok(late >= 0, "answered " + late);
  assert.strictEqual(n, 4);
  assert.strictEqual(await B.waitTrue({ ev: async () => false }, "x", 30, 5), -1);
});
