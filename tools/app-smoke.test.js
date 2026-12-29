// Tests of tools/app-smoke.js against a FAKE program written here (an in-process HTTP server that behaves like the app's API, started
// through a tiny node script that prints the address line). No real executable and no network. Run: node --test tools/app-smoke.test.js
// Teeth: each planted bug of the fake program must make exactly the step that watches for it fail, and the token and the API key
// must never reach the written report.
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("assert");
const http = require("http");
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const S = require("./app-smoke.js");

const TOKEN = crypto.randomBytes(16).toString("hex");
const KEY = "buriti-" + crypto.randomBytes(16).toString("hex");
const MODEL = Buffer.from("GGUF" + "x".repeat(200));
const MODEL_SHA = crypto.createHash("sha256").update(MODEL).digest("hex");

// bugs: emptyChat, plainHistory, v1NoAuth, apiNoToken, tokenInTitle, badSize, noKeyFile, neverReady
async function fakeApp(home, bugs = {}) {
  fs.mkdirSync(path.join(home, "models"), { recursive: true });
  fs.mkdirSync(path.join(home, "history"), { recursive: true });
  if (!bugs.noKeyFile) fs.writeFileSync(path.join(home, "api-key.txt"), KEY + "\n");
  const st = { dl: null, engine: "stopped", settings: { engine_kind: "llama", model: "", model_path: "" }, chats: new Map() };
  const srv = http.createServer((req, res) => {
    let body = "";
    req.on("data", (d) => (body += d));
    req.on("end", () => {
      const send = (code, obj, type = "application/json") => { res.writeHead(code, { "content-type": type }); res.end(typeof obj === "string" ? obj : JSON.stringify(obj)); };
      const u = req.url.split("?")[0];
      if (u === "/") return send(200, `<html><head><title>Buriti${bugs.tokenInTitle ? " " + TOKEN : ""}</title></head><body></body></html>`, "text/html");
      if (u.startsWith("/v1/")) {
        const okKey = (req.headers.authorization || "") === "Bearer " + KEY;
        if (!okKey && !bugs.v1NoAuth) return send(401, { error: { message: "no key" } });
        if (u === "/v1/models") return send(200, { object: "list", data: [{ id: "tiny.gguf" }] });
        if (u === "/v1/chat/completions") return send(200, { choices: [{ message: { content: bugs.emptyChat ? "" : "Hello there." } }] });
      }
      if (u.startsWith("/api/")) {
        if (req.headers["x-buriti-token"] !== TOKEN && !bugs.apiNoToken) return send(401, "no");
        const j = body ? JSON.parse(body) : {};
        if (u === "/api/settings" && req.method === "GET") return send(200, st.settings);
        if (u === "/api/settings") { st.settings = j; return send(200, { settings: j, restarted: false }); }
        if (u === "/api/engine/status") return send(200, { state: st.engine });
        if (u === "/api/catalog") return send(200, { entries: [
          { id: "big", file: "big.gguf", size: 9e9, native: true, embedding: false, rerank: false, vision: false, audio: false, translation: false, parts: 1 },
          { id: "emb", file: "emb.gguf", size: 10, native: true, embedding: true, rerank: false, vision: false, audio: false, translation: false, parts: 1 },
          { id: "tiny", file: "tiny.gguf", size: MODEL.length + (bugs.badSize ? 1 : 0), native: true, embedding: false, rerank: false, vision: false, audio: false, translation: false, parts: 1 },
        ] });
        if (u === "/api/catalog/download") { st.dl = { id: j.id, state: "running" }; setTimeout(() => { fs.writeFileSync(path.join(home, "models", "tiny.gguf"), MODEL); st.dl.state = "done"; }, 60); return send(200, { ok: true }); }
        if (u === "/api/downloads") return send(200, st.dl ? [st.dl] : []);
        if (u === "/api/engine/start") { st.engine = "starting"; if (!bugs.neverReady) setTimeout(() => (st.engine = "ready"), 60); return send(200, { ok: true }); }
        if (u === "/api/engine/stop") { st.engine = "stopped"; return send(200, { ok: true }); }
        if (u === "/api/chat") {
          res.writeHead(200, { "content-type": "text/event-stream" });
          const parts = bugs.emptyChat ? [] : ["Hel", "lo", " there"];
          for (const p of parts) res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: p } }] })}\n\n`);
          return res.end("data: [DONE]\n\n");
        }
        if (u === "/api/chats" && req.method === "POST") { const id = "c" + st.chats.size; st.chats.set(id, null); return send(200, { id }); }
        const m = /^\/api\/chats\/(\w+)$/.exec(u);
        if (m) {
          const f = path.join(home, "history", m[1] + ".chat");
          if (req.method === "PUT") { st.chats.set(m[1], j); fs.writeFileSync(f, bugs.plainHistory ? Buffer.from(JSON.stringify(j)) : Buffer.concat([Buffer.from("BRT1"), crypto.randomBytes(80)])); return send(200, { ok: true }); }
          if (req.method === "GET") return send(200, st.chats.get(m[1]));
          if (req.method === "DELETE") { fs.rmSync(f, { force: true }); return send(200, { ok: true }); }
        }
      }
      send(404, "none");
    });
  });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const script = path.join(home, "..", "fake-bin-" + process.pid + "-" + srv.address().port + ".js");
  fs.writeFileSync(script, `console.log("[native] fake cpu path: avx2");\nconsole.log("Open http://127.0.0.1:${srv.address().port}/#token=${TOKEN}");\nsetInterval(() => {}, 1000);\n`);
  return { srv, script, stop: () => { srv.close(); try { fs.rmSync(script, { force: true }); } catch (_) {} } };
}

async function runWith(bugs, extra = {}) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-home-"));
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-out-"));
  const f = await fakeApp(home, bugs);
  try {
    const R = await S.run({ exe: process.execPath, args: [f.script], home, out, pollMs: 20, engineTimeoutMs: extra.engineTimeoutMs || 5000, downloadTimeoutMin: 0.2, catalogSrc: extra.catalogSrc, env: { ...(extra.env || {}) } });
    return { R, out, text: fs.readFileSync(path.join(out, "app-smoke.json"), "utf8") };
  } finally { f.stop(); }
}
const failed = (R) => R.steps.filter((s) => s.ok === false).map((s) => s.name);
const CATALOG_SRC = (sha) => JSON.stringify({ models: [{ id: "other", sha256: "0".repeat(64) }, { id: "tiny", sha256: sha }] });

test("catalogSha and pickModel", () => {
  assert.strictEqual(S.catalogSha(CATALOG_SRC("a".repeat(64)), "tiny"), "a".repeat(64));
  assert.strictEqual(S.catalogSha(CATALOG_SRC("a".repeat(64)), "none"), null);
  const pick = S.pickModel([{ id: "v", size: 5, native: true, vision: true }, { id: "e", size: 6, native: true, embedding: true }, { id: "x", size: 9, native: false }, { id: "b", size: 80, native: true }, { id: "s", size: 70, native: true }]);
  assert.strictEqual(pick.id, "s", "the smallest native chat entry; vision, embedding and non-native entries are skipped");
});

test("a healthy fake program passes every step; the report has the facts and no secret", async () => {
  const { R, text } = await runWith({}, { catalogSrc: CATALOG_SRC(MODEL_SHA) });
  assert.deepStrictEqual(failed(R), [], JSON.stringify(R.steps.filter((s) => !s.ok)));
  assert.strictEqual(R.summary.failed, 0);
  assert.strictEqual(R.model.id, "tiny");
  assert.strictEqual(R.model.sha256_matches_catalog_source, true);
  assert.ok(R.binary.bytes > 1000 && R.startup_ms >= 0);
  assert.strictEqual(R.chat.characters, "Hello there".length);
  assert.ok(R.chat.done_marker && R.chat.content_chunks === 3);
  assert.strictEqual(R.history.plain_text_found, false);
  assert.ok(R.engine_log.some((l) => /avx2/.test(l)), "the CPU-path line of the program is kept");
  assert.ok(!text.includes(TOKEN) && !text.includes(KEY), "neither the token nor the key is in the report");
  assert.ok(/NOT a speed claim/.test(text));
});

test("teeth: the session token in the page title is redacted from the written report", async () => {
  const { R, text } = await runWith({ tokenInTitle: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) });
  assert.ok(R.steps[1].detail.includes("title"), "the title is reported");
  assert.ok(!text.includes(TOKEN), "the token must be replaced");
  assert.ok(text.includes("<redacted>"));
});

test("teeth: an empty chat answer fails the chat step and the /v1 step", async () => {
  const { R } = await runWith({ emptyChat: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) });
  const f = failed(R);
  assert.ok(f.some((n) => n.startsWith("POST /api/chat")), f.join("|"));
  assert.ok(f.some((n) => n.startsWith("POST /v1/chat/completions")), f.join("|"));
  assert.strictEqual(f.length, 2);
});

test("teeth: a history file in plain text fails only the history step", async () => {
  const { R } = await runWith({ plainHistory: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) });
  assert.deepStrictEqual(failed(R), ["a saved conversation is a file that is not plain text"]);
});

test("teeth: /v1 without a key check, an API without the token check, a wrong file size and a wrong catalog hash are each caught", async () => {
  assert.deepStrictEqual(failed((await runWith({ v1NoAuth: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) })).R), ["GET /v1/models works with the key and is refused without it", "POST /v1/chat/completions (max_tokens 8) answers with the key and is refused without it"]);
  assert.deepStrictEqual(failed((await runWith({ apiNoToken: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) })).R), ["the API refuses a call without the session token"]);
  const sz = failed((await runWith({ badSize: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) })).R);
  assert.ok(sz.includes("the program downloads the model with its own SHA-256 check"), sz.join("|"));
  const sha = (await runWith({}, { catalogSrc: CATALOG_SRC("b".repeat(64)) })).R;
  assert.ok(failed(sha).includes("the program downloads the model with its own SHA-256 check"));
  assert.ok(sha.steps.find((s) => s.ok === false).detail.includes("differs from src/catalog/data.json"));
});

test("steps that depend on a failed one are skipped, not run: an engine that never gets ready", async () => {
  const { R } = await runWith({ neverReady: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA), engineTimeoutMs: 400 });
  const f = failed(R);
  assert.deepStrictEqual(f, ["own engine (native) selected with that model and started"]);
  assert.ok(R.steps.some((s) => s.ok === null && /POST \/api\/chat/.test(s.name)), "the chat step is recorded as skipped");
});

test("a missing key file fails its step and skips the /v1 steps; a missing executable is reported", async () => {
  const { R } = await runWith({ noKeyFile: true }, { catalogSrc: CATALOG_SRC(MODEL_SHA) });
  assert.deepStrictEqual(failed(R), ["api-key.txt exists in the temporary data folder"]);
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-out-"));
  const R2 = await S.run({ exe: path.join(out, "does-not-exist"), out, home: fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-home-")) });
  assert.strictEqual(R2.summary.failed, 1);
  assert.ok(/not found/.test(R2.steps[0].detail));
});

test("a program that exits at once is reported with its output, never hangs", async () => {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-out-"));
  const script = path.join(out, "die.js");
  fs.writeFileSync(script, 'console.log("fatal: port busy"); process.exit(3);');
  const R = await S.run({ exe: process.execPath, args: [script], out, home: fs.mkdtempSync(path.join(os.tmpdir(), "smoke-test-home-")) });
  assert.strictEqual(R.summary.failed, 1);
  assert.ok(/port busy/.test(R.steps[0].detail) && /exited/.test(R.steps[0].detail));
});

test("the redactor removes secrets and the user part of home paths", () => {
  const r = S.makeRedactor(["abcdef123456"]);
  assert.strictEqual(r("x abcdef123456 y"), "x <redacted> y");
  const h = "/ho" + "me/somebody/app";
  assert.ok(!r("path " + h).includes("somebody"));
  assert.ok(!r("C:\\Us" + "ers\\Somebody\\app").includes("Somebody"));
});
