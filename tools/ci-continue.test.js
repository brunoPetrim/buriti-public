// Tests of tools/ci-continue.js without the client, the program or the network:   node tools/ci-continue.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const assert = require("assert"), fs = require("fs"), os = require("os"), path = require("path"), http = require("http"), crypto = require("crypto"), net = require("net");
const C = require("./ci-continue.js");
const cases = [];
const test = (n, f) => cases.push([n, f]);

test("only the reviewed file is accepted", () => {
  const buf = Buffer.from("abc"), want = { size: 3, sha512: crypto.createHash("sha512").update("abc").digest("base64") };
  assert.strictEqual(C.checkFile(buf, want), null);
  assert.match(C.checkFile(Buffer.from("abd"), want), /SHA-512/);
  assert.match(C.checkFile(Buffer.from("abcd"), want), /size/);
  assert.strictEqual(Buffer.from(C.PACKAGE.sha512, "base64").length, 64);
  assert.ok(C.PACKAGE.url.endsWith(`cli-${C.PACKAGE.version}.tgz`));
});

test("an archive with a link or a name outside the folder is refused", () => {
  const ok = "-rw-r--r-- 0/0            1234 1985-10-26 08:15 package/dist/cn.js\ndrwxr-xr-x 0/0 0 1985-10-26 08:15 package/a b/";
  assert.strictEqual(C.checkNames(ok), null);
  for (const bad of ["lrwxrwxrwx 0/0 0 1985-10-26 08:15 package/x -> /etc/passwd", "-rw-r--r-- 0/0 1 1985-10-26 08:15 package/../x", "-rw-r--r-- 0/0 1 1985-10-26 08:15 /etc/x", "-rw-r--r-- 0/0 1 1985-10-26 08:15 other/x"]) assert.ok(C.checkNames(ok + "\n" + bad), bad);
  assert.ok(C.checkNames(""));
});

const sse = (evs) => evs.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") + "data: [DONE]\n\n";
const ch = (delta, finish_reason = null) => ({ choices: [{ index: 0, delta, finish_reason }] });

test("an answer is read from a stream and from one object", () => {
  const r = C.readAnswer(sse([ch({ content: "a" }), ch({ tool_calls: [{ index: 0, function: { name: "Read", arguments: "{\"f\":" } }] }), ch({ tool_calls: [{ index: 0, function: { arguments: "1}" } }] }), ch({}, "tool_calls")]));
  assert.deepStrictEqual([r.text, r.calls, r.finish, r.error], ["a", [{ name: "Read", args: "{\"f\":1}" }], "tool_calls", null]);
  assert.strictEqual(C.readAnswer(JSON.stringify({ choices: [{ message: { content: "x" }, finish_reason: "stop" }] })).text, "x");
  assert.ok(C.readAnswer(sse([{ error: { message: "no" } }])).error);
});

test("the verdict: a broken connection fails, a weak model is a finding", () => {
  const task = C.TASKS[1], r = { code: 0, out: "It is " + C.CODE, late: false, project: "." };
  const e = (o, a) => ({ path: "/v1/chat/completions", status: 200, tools: ["Read"], results: 0, answer: { text: "", calls: [], finish: "stop", error: null, ...a }, ...o });
  const call = { calls: [{ name: "Read", args: "{}" }], finish: "tool_calls" };
  const good = [e({}, call), e({ results: 1 })];
  assert.strictEqual(C.judge(task, r, good).kind, "PASS");
  assert.match(C.judge(task, r, good).text, /tools offered: Read; calls: Read/);
  assert.strictEqual(C.judge(task, { ...r, out: "no idea" }, good).kind, "FINDING");
  const bad = {
    "code 1": [{ ...r, code: 1 }, good], "in time": [{ ...r, late: true }, good], "never asked": [r, []],
    "answered 400": [r, [e({ status: 400, answer: null, body: "nope" })]], "was cut": [r, [e({ answer: null })]], "without a finish": [r, [e({}, { finish: null })]],
    "does not offer": [r, [e({}, { ...call, calls: [{ name: "Reed", args: "{}" }] }), e({ results: 1 })]], "not JSON": [r, [e({}, { ...call, calls: [{ name: "Read", args: "{" }] }), e({ results: 1 })]],
    "finish_reason stop": [r, [e({}, { ...call, finish: "stop" }), e({ results: 1 })]], "never sent the result": [r, [e({}, call)]], "inside the answer": [r, [e({}, { error: "x" })]],
  };
  for (const [why, [res, log]] of Object.entries(bad)) {
    const v = C.judge(task, res, log);
    assert.strictEqual(v.kind, "FAIL", why);
    assert.ok(v.text.includes(why), `${why}: ${v.text}`);
  }
});

test("an open network is noticed, a closed one too", async () => {
  const s = net.createServer(() => {}).listen(0, "127.0.0.1");
  await new Promise((r) => s.on("listening", r));
  const port = s.address().port;
  assert.strictEqual(await C.outside([["127.0.0.1", port]], 1000), true);
  await new Promise((r) => s.close(r));
  assert.strictEqual(await C.outside([["127.0.0.1", port]], 1000), false);
});

test("a stand-in client works through the recorder, in an empty environment", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cont-"));
  let asked = 0;
  const srv = http.createServer((q, a) => {
    let b = ""; q.on("data", (d) => (b += d)); q.on("end", () => {
      assert.strictEqual(q.headers.authorization, "Bearer KEY");
      const back = JSON.parse(b).messages.find((m) => m.role === "tool");
      asked++;
      a.writeHead(200, { "content-type": "text/event-stream" });
      a.end(back ? sse([ch({ content: back.content }), ch({}, "stop")]) : sse([ch({ tool_calls: [{ index: 0, function: { name: "Read", arguments: "{\"filepath\":\"note.txt\"}" } }] }), ch({}, "tool_calls")]));
    });
  }).listen(0, "127.0.0.1");
  await new Promise((r) => srv.on("listening", r));
  // does what the real one does with a tool: asks, runs the call, sends the result back, prints the answer
  const fake = path.join(dir, "fake.js");
  fs.writeFileSync(fake, `
    const fs = require("fs"), a = process.argv, cfg = fs.readFileSync(a[a.indexOf("--config") + 1], "utf8");
    const base = /apiBase: (\\S+)/.exec(cfg)[1], key = /apiKey: (\\S+)/.exec(cfg)[1];
    if (process.env.SECRET_OF_THE_JOB || process.env.CONTINUE_METRICS_ENABLED !== "0" || a.filter((x) => x === "--exclude").length !== 2 || a[a.indexOf("--allow") + 1] !== "Write") process.exit(9);
    const ask = async (messages) => (await fetch(base + "/chat/completions", { method: "POST", headers: { authorization: "Bearer " + key }, body: JSON.stringify({ messages, stream: true, tools: [{ type: "function", function: { name: "Read" } }] }) })).text();
    (async () => {
      await ask([{ role: "user", content: a.at(-1) }]);
      const t = await ask([{ role: "tool", content: fs.readFileSync("note.txt", "utf8") }]);
      console.log(/"content":"([^"]*?)(\\\\n)?"/.exec(t)[1]);
    })();`);
  process.env.SECRET_OF_THE_JOB = "x";
  const rec = await C.recorder("http://127.0.0.1:" + srv.address().port);
  try {
    const r = await C.client(fake, C.TASKS[1], path.join(dir, "run"), rec.base, "KEY", 20000);
    const v = C.judge(C.TASKS[1], r, rec.log);
    assert.strictEqual(v.kind, "PASS", v.text + r.err);
    assert.strictEqual(asked, 2);
    const slow = path.join(dir, "slow.js");
    fs.writeFileSync(slow, "setInterval(() => {}, 1000)");
    assert.strictEqual((await C.client(slow, C.TASKS[0], path.join(dir, "run2"), rec.base, "KEY", 700)).late, true);
  } finally { delete process.env.SECRET_OF_THE_JOB; rec.close(); srv.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});

(async () => {
  let bad = 0;
  for (const [n, f] of cases) { try { await f(); console.log("ok   " + n); } catch (e) { bad++; console.log("FAIL " + n + "\n" + (e.stack || e)); } }
  console.log(bad ? bad + " failed" : cases.length + " passed");
  process.exit(bad ? 1 : 0);
})();
