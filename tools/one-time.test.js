// The page side of the one-time code (src/one_time.rs): the code leaves the address at once, is changed for the token, and the calls wait for it.
// The piece of web/index.html is run with a fake browser; nothing is started. Run: node --test tools/one-time.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const idx = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").replace(/\r\n/g, "\n");
const from = idx.indexOf("try {\n  const m = location.hash.match(/token=");
const to = idx.indexOf("function history_replace()");
const line = idx.slice(to, idx.indexOf("\n", to));
const apiFrom = idx.indexOf("async function api(path");
const api = idx.slice(apiFrom, idx.indexOf("\n}", apiFrom) + 2);

function page(hash, answer, stored) {
  assert.ok(from > 0 && to > from && apiFrom > 0, "the pieces are in the page");
  const log = [], store = new Map(stored ? [["buriti-token", stored]] : []);
  const ctx = {
    location: { hash, pathname: "/" },
    sessionStorage: { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, v) },
    window: { history: { replaceState: (a, b, url) => log.push("address " + url) } },
    fetch: async (url, o) => {
      log.push(url + " " + (o.headers["X-Buriti-Token"] === undefined ? "-" : o.headers["X-Buriti-Token"]));
      if (url === "/api/instance/enter") { ctx.sent = o; await new Promise((r) => setImmediate(r)); return answer(); }
      return { ok: true, status: 200 };
    },
    sessionExpired: () => {}, t: (k) => k, JSON, Error,
  };
  vm.runInNewContext('let TOKEN = "";\n' + idx.slice(from, to) + line + "\n" + api + "\nthis.api = api; this.token = () => TOKEN;", ctx);
  return { ctx, log, store };
}
const ok = () => ({ ok: true, json: async () => ({ token: "tok" }) });

test("a code is removed from the address, changed for the token, and the first call waits", async () => {
  const p = page("#code=0123456789abcdef0123456789abcdef", ok);
  assert.strictEqual(p.log[0], "address /", "before anything is asked");
  await p.ctx.api("/system");
  assert.deepStrictEqual(p.log, ["address /", "/api/instance/enter -", "/api/system tok"]);
  assert.deepStrictEqual(JSON.parse(p.ctx.sent.body), { code: "0123456789abcdef0123456789abcdef" });
  assert.strictEqual(p.ctx.sent.headers["Content-Type"], "application/json");
  assert.strictEqual(p.store.get("buriti-token"), "tok", "kept for this tab: a reload works");
});

test("a reload uses the kept token and asks for nothing", async () => {
  const p = page("", ok, "tok");
  await p.ctx.api("/system");
  assert.deepStrictEqual(p.log, ["/api/system tok"]);
});

test("the printed address with the token works as before, more than once", async () => {
  for (let i = 0; i < 2; i++) {
    const p = page("#token=abc123", ok);
    await p.ctx.api("/system");
    assert.deepStrictEqual(p.log, ["address /", "/api/system abc123"]);
  }
});

test("a used code or no answer: the tab keeps the token it had, and the calls go on", async () => {
  for (const bad of [() => ({ ok: false, json: async () => ({}) }), () => { throw new Error("offline"); }]) {
    const p = page("#code=00", bad, "old");
    await p.ctx.api("/system");
    assert.strictEqual(p.log[p.log.length - 1], "/api/system old");
    assert.strictEqual(p.store.get("buriti-token"), "old");
  }
});
