// Tests of tools/ci-llama.js: the manifest, the verified download, the tar refusals, the binary gate, the driving of llama-server and llama-bench
// against FAKES (no llama.cpp is downloaded or run here). Run: node --test tools/ci-llama.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const http = require("http");
const { EventEmitter } = require("events");
const { Readable } = require("stream");
const L = require("./ci-llama.js");

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "ci-llama-test-"));

// ---------- a tiny tar writer, so that the tests can build hostile archives
function header(name, { type = "0", size = 0, mode = 0o644, link = "" } = {}) {
  const h = Buffer.alloc(512, 0);
  h.write(name, 0, 100, "utf8");
  h.write(mode.toString(8).padStart(7, "0") + "\0", 100);
  h.write("0000000\0", 108);
  h.write("0000000\0", 116);
  h.write(size.toString(8).padStart(11, "0") + "\0", 124);
  h.write("00000000000\0", 136);
  h.write("        ", 148);
  h.write(type, 156);
  h.write(link, 157, 100, "utf8");
  h.write("ustar\0", 257);
  h.write("00", 263);
  let sum = 0;
  for (let i = 0; i < 512; i++) sum += h[i];
  h.write(sum.toString(8).padStart(6, "0") + "\0 ", 148);
  return h;
}
function tar(entries) {
  const parts = [];
  for (const e of entries) {
    const data = e.data ? Buffer.from(e.data) : Buffer.alloc(0);
    parts.push(header(e.name, { type: e.type || "0", size: data.length, mode: e.mode, link: e.link }));
    if (data.length) { parts.push(data); parts.push(Buffer.alloc((512 - (data.length % 512)) % 512)); }
  }
  parts.push(Buffer.alloc(1024));
  return zlib.gzipSync(Buffer.concat(parts));
}
const good = () => tar([
  { name: "llama-b1/", type: "5", mode: 0o755 },
  { name: "llama-b1/llama-server", data: "#!/bin/sh\n", mode: 0o755 },
  { name: "llama-b1/llama-bench", data: "#!/bin/sh\n", mode: 0o755 },
  { name: "llama-b1/llama-connect", data: "never", mode: 0o755 },
  { name: "llama-b1/libx.so.1", data: "lib", mode: 0o755 },
  { name: "llama-b1/libx.so", type: "2", link: "libx.so.1" },
]);

// ---------- the manifest
test("the repository manifest has the three reviewed hashes of b13683", () => {
  const m = L.parseManifest(fs.readFileSync(path.join(__dirname, "llama-cpp-ci-manifest.txt"), "utf8"));
  assert.strictEqual(m.tag, "b13683");
  assert.deepStrictEqual(m.files["llama-b13683-bin-ubuntu-x64.tar.gz"], { sha256: "1281913e3e54566a8bb2f2bea9303f9554cabe8139c88d84626abd00757f29c3", bytes: 24819461 });
  assert.deepStrictEqual(m.files["llama-b13683-bin-ubuntu-arm64.tar.gz"], { sha256: "b9768e6ac16a0f17f7b621adf5b72efed982f418899bc028c54b32876487b24a", bytes: 20251875 });
  assert.deepStrictEqual(m.files["llama-b13683-bin-macos-arm64.tar.gz"], { sha256: "6883f442716abeedd0aedb4cf896a27d2ac20d01a5c0b2acd3bfa02104e240c7", bytes: 17906451 });
  assert.strictEqual(Object.keys(m.files).length, 3);
});
test("a manifest with a bad line, no tag or a file of another tag is refused", () => {
  const h = "a".repeat(64);
  assert.throws(() => L.parseManifest("tag b1\nnonsense"), /unreadable/);
  assert.throws(() => L.parseManifest(`${h} 5 llama-b13683-bin-ubuntu-x64.tar.gz`), /no `tag`/);
  assert.throws(() => L.parseManifest(`tag b13683\n${h} 5 llama-b99999-bin-ubuntu-x64.tar.gz`), /does not belong/);
  assert.throws(() => L.parseManifest(`tag b13683\n${h.slice(1)} 5 llama-b13683-bin-ubuntu-x64.tar.gz`), /unreadable/);
});
test("asset names for the three runners; any other platform is refused", () => {
  assert.strictEqual(L.assetName("b1", "linux", "x64"), "llama-b1-bin-ubuntu-x64.tar.gz");
  assert.strictEqual(L.assetName("b1", "linux", "arm64"), "llama-b1-bin-ubuntu-arm64.tar.gz");
  assert.strictEqual(L.assetName("b1", "darwin", "arm64"), "llama-b1-bin-macos-arm64.tar.gz");
  assert.throws(() => L.assetName("b1", "win32", "x64"), /no reviewed/);
  assert.throws(() => L.assetName("b1", "darwin", "x64"), /no reviewed/);
});

// ---------- URLs and the verified download
test("only https URLs (and only the allowed hosts) pass", () => {
  assert.ok(L.checkUrl("https://github.com/ggml-org/llama.cpp/releases/download/b13683/x.tar.gz", { hostSuffixes: ["github.com"] }));
  assert.throws(() => L.checkUrl("http://github.com/x"), /not an https/);
  assert.throws(() => L.checkUrl("https://evil.example/x", { hostSuffixes: ["github.com"] }), /host not allowed/);
  assert.throws(() => L.checkUrl("https://notgithub.com/x", { hostSuffixes: ["github.com"] }), /host not allowed/);
  assert.throws(() => L.checkUrl("ftp://github.com/x"), /not an https/);
  assert.throws(() => L.checkUrl("not a url"), /not a URL/);
});
const fakeGet = (routes) => async (url) => {
  const r = routes[url];
  if (!r) return { status: 404, headers: {}, stream: Readable.from([]) };
  if (r.redirect) return { status: 302, headers: { location: r.redirect }, stream: Readable.from([]) };
  return { status: 200, headers: {}, stream: Readable.from([r.body]) };
};
test("a download with the right SHA-256 and size is kept; the .part file is gone", async () => {
  const d = tmp(), body = Buffer.from("hello llama");
  const exp = { sha256: L.sha256Buf(body), bytes: body.length };
  const r = await L.downloadVerified("https://github.com/a/b", path.join(d, "f.bin"), exp, { get: fakeGet({ "https://github.com/a/b": { body } }) });
  assert.strictEqual(r.sha256, exp.sha256);
  assert.deepStrictEqual(fs.readdirSync(d), ["f.bin"]);
});
test("TEETH: a wrong SHA-256 is refused and nothing is kept", async () => {
  const d = tmp(), body = Buffer.from("hello llama");
  const exp = { sha256: L.sha256Buf(Buffer.from("something else")), bytes: body.length };
  await assert.rejects(L.downloadVerified("https://github.com/a/b", path.join(d, "f.bin"), exp, { get: fakeGet({ "https://github.com/a/b": { body } }) }), /MISMATCH/);
  assert.deepStrictEqual(fs.readdirSync(d), []);
});
test("TEETH: a wrong size, or more bytes than expected, is refused", async () => {
  const d = tmp(), body = Buffer.from("hello llama");
  await assert.rejects(L.downloadVerified("https://github.com/a/b", path.join(d, "a"), { sha256: L.sha256Buf(body), bytes: body.length + 1 }, { get: fakeGet({ "https://github.com/a/b": { body } }) }), /MISMATCH/);
  await assert.rejects(L.downloadVerified("https://github.com/a/b", path.join(d, "b"), { sha256: L.sha256Buf(body), bytes: 3 }, { get: fakeGet({ "https://github.com/a/b": { body } }) }), /more than/);
  assert.deepStrictEqual(fs.readdirSync(d), []);
});
test("a redirect is followed over https only; a redirect to http is refused", async () => {
  const d = tmp(), body = Buffer.from("payload");
  const exp = { sha256: L.sha256Buf(body), bytes: body.length };
  const ok = await L.downloadVerified("https://github.com/a", path.join(d, "ok"), exp, { get: fakeGet({ "https://github.com/a": { redirect: "https://objects.githubusercontent.com/x" }, "https://objects.githubusercontent.com/x": { body } }) });
  assert.strictEqual(ok.bytes, body.length);
  await assert.rejects(L.downloadVerified("https://github.com/a", path.join(d, "bad"), exp, { get: fakeGet({ "https://github.com/a": { redirect: "http://evil.example/x" } }) }), /not an https/);
  await assert.rejects(L.downloadVerified("https://github.com/a", path.join(d, "bad2"), exp, { get: fakeGet({}) }), /HTTP 404/);
});
test("HTTP 429 is retried (Retry-After honoured, capped), a permanent 429 gives up after the retries, a 404 is never retried", async () => {
  const d = tmp(), body = Buffer.from("payload");
  const exp = { sha256: L.sha256Buf(body), bytes: body.length };
  const waits = [];
  const sleepFn = async (ms) => { waits.push(ms); };
  let calls = 0;
  const flaky = async () => (++calls <= 2 ? { status: 429, headers: { "retry-after": "7" }, stream: Readable.from([]) } : { status: 200, headers: {}, stream: Readable.from([body]) });
  const r = await L.downloadVerified("https://github.com/a/b", path.join(d, "f"), exp, { get: flaky, sleepFn });
  assert.strictEqual(r.bytes, body.length);
  assert.deepStrictEqual(waits, [7000, 7000]);
  waits.length = 0; calls = 0;
  const always = async () => { calls++; return { status: 429, headers: { "retry-after": "9999" }, stream: Readable.from([]) }; };
  await assert.rejects(L.downloadVerified("https://github.com/a/b", path.join(d, "g"), exp, { get: always, sleepFn, retries: 3 }), /HTTP 429/);
  assert.strictEqual(calls, 4);
  assert.deepStrictEqual(waits, [120000, 120000, 120000]);
  calls = 0; waits.length = 0;
  const nf = async () => { calls++; return { status: 404, headers: {}, stream: Readable.from([]) }; };
  await assert.rejects(L.downloadVerified("https://github.com/a/b", path.join(d, "h"), exp, { get: nf, sleepFn }), /HTTP 404/);
  assert.strictEqual(calls, 1);
  assert.deepStrictEqual(waits, []);
});
test("no hash or no size = refused before any request", async () => {
  const d = tmp();
  let called = false;
  const get = async () => { called = true; return { status: 200, headers: {}, stream: Readable.from([]) }; };
  await assert.rejects(L.downloadVerified("https://github.com/a", path.join(d, "x"), { sha256: "zz", bytes: 1 }, { get }), /no valid SHA-256/);
  await assert.rejects(L.downloadVerified("https://github.com/a", path.join(d, "x"), { sha256: "a".repeat(64) }, { get }), /no valid size/);
  assert.strictEqual(called, false);
});

// ---------- the tar: list first, refuse, extract into a new empty folder
test("a normal package lists and extracts; the executable bit is kept", () => {
  const gz = good();
  assert.strictEqual(L.listTarGz(gz).length, 6);
  const d = path.join(tmp(), "pkg");
  const r = L.extractTarGz(gz, d);
  assert.strictEqual(r.files, 4);
  assert.ok(L.findBinary(d, "llama-server"));
  assert.ok(L.findBinary(d, "llama-bench"));
  if (process.platform !== "win32") assert.ok(fs.statSync(L.findBinary(d, "llama-server")).mode & 0o111);
});
const refuse = (name, entries, re) => test(`TEETH: ${name} is refused and nothing is extracted`, () => {
  const d = path.join(tmp(), "pkg");
  assert.throws(() => L.listTarGz(tar(entries)), re);
  assert.throws(() => L.extractTarGz(tar(entries), d), re);
  assert.ok(!fs.existsSync(d), "the folder must not even be created");
});
refuse("a `..` member", [{ name: "pkg/../../evil", data: "x" }], /"\.\." segment/);
refuse("a member that ends in ..", [{ name: "pkg/..", type: "5" }], /"\.\." segment/);
refuse("an absolute member", [{ name: "/etc/cron.d/x", data: "x" }], /absolute path/);
refuse("a Windows drive path", [{ name: "C:/x", data: "x" }], /absolute path/);
refuse("a backslash name", [{ name: "pkg\\..\\x", data: "x" }], /backslash/);
refuse("an absolute symbolic link", [{ name: "pkg/l", type: "2", link: "/etc/passwd" }], /absolute or unsafe/);
refuse("a link that leaves the folder", [{ name: "pkg/l", type: "2", link: "../../x" }], /leaves the extraction folder/);
refuse("a link that leaves by a deeper path", [{ name: "pkg/a/l", type: "2", link: "../../../x" }], /leaves the extraction folder/);
refuse("a hard link", [{ name: "pkg/h", type: "1", link: "pkg/x" }], /hard link/);
refuse("a device", [{ name: "pkg/dev", type: "3" }], /device, fifo or unknown/);
refuse("a fifo", [{ name: "pkg/f", type: "6" }], /device, fifo or unknown/);
test("a link inside the folder is fine, also one that goes up and down again", () => {
  assert.strictEqual(L.listTarGz(tar([{ name: "pkg/a/l", type: "2", link: "../b/x" }, { name: "pkg/b/x", data: "1" }])).length, 2);
});
test("TEETH: a member that goes through an earlier symbolic link is refused", () => {
  const gz = tar([{ name: "pkg/sub/", type: "5" }, { name: "pkg/link", type: "2", link: "sub" }, { name: "pkg/link/inside", data: "x" }]);
  const d = path.join(tmp(), "pkg");
  assert.throws(() => L.extractTarGz(gz, d), /through a symbolic link/);
});
test("TEETH: a damaged header (checksum) is refused", () => {
  const raw = zlib.gunzipSync(good());
  raw[10] ^= 0x41;
  assert.throws(() => L.listTarGz(zlib.gzipSync(raw)), /checksum/);
});
test("extraction goes only into a NEW or EMPTY folder", () => {
  const base = tmp();
  const full = path.join(base, "full");
  fs.mkdirSync(full);
  fs.writeFileSync(path.join(full, "keep.txt"), "mine");
  assert.throws(() => L.extractTarGz(good(), full), /not empty/);
  assert.strictEqual(fs.readFileSync(path.join(full, "keep.txt"), "utf8"), "mine");
  const empty = path.join(base, "empty");
  fs.mkdirSync(empty);
  assert.ok(L.extractTarGz(good(), empty).files > 0);
});
test("a file name that repeats is not silently overwritten", () => {
  assert.throws(() => L.extractTarGz(tar([{ name: "pkg/a", data: "1" }, { name: "pkg/a", data: "2" }]), path.join(tmp(), "pkg")), /EEXIST/);
});

// ---------- the binary gate
test("only llama-server and llama-bench may be started; llama-connect and every other binary are refused", () => {
  const root = tmp();
  const f = (n) => path.join(root, "pkg", n);
  assert.strictEqual(L.checkBinary(f("llama-server"), root), "llama-server");
  assert.strictEqual(L.checkBinary(f("llama-bench.exe"), root), "llama-bench");
  for (const n of ["llama-connect", "llama-connect.exe", "llama-cli", "llama-quantize", "llama-mtmd-cli", "ggml-rpc-server", "sh", "llama-server-evil"]) assert.throws(() => L.checkBinary(f(n), root), /refused/, n);
  assert.throws(() => L.checkBinary(f("llama-connect"), root), /remote-connection/);
  assert.throws(() => L.checkBinary(path.join(os.tmpdir(), "llama-server"), root), /not inside/);
  assert.throws(() => L.checkBinary(path.join(root, "pkg", "..", "..", "llama-server"), root), /not inside/);
});
test("arguments that would expose the server or reach a remote machine are refused", () => {
  for (const a of ["--host", "--host=0.0.0.0", "-host", "--rpc", "-rpc", "--api-key"]) assert.throws(() => L.checkArgs([a]), /not allowed/, a);
  L.checkArgs(["-m", "x.gguf", "-t", "4", "-dev", "none"]);
});
test("LlamaServer refuses llama-bench, llama-connect and a host argument at construction", () => {
  const root = tmp();
  assert.throws(() => new L.LlamaServer({ bin: path.join(root, "llama-bench"), root, args: [] }), /llama-server only/);
  assert.throws(() => new L.LlamaServer({ bin: path.join(root, "llama-connect"), root, args: [] }), /remote-connection/);
  assert.throws(() => new L.LlamaServer({ bin: path.join(root, "llama-server"), root, args: ["--host", "0.0.0.0"] }), /not allowed/);
});

// ---------- prepareLlama end to end with a fake transport
test("prepareLlama: verifies, lists, extracts into the new folder and finds both binaries; the archive is deleted", async () => {
  const d = tmp();
  const gz = good();
  const manifest = path.join(d, "m.txt");
  const plat = process.platform === "darwin" ? "darwin" : "linux";
  const arch = process.platform === "darwin" ? "arm64" : process.arch === "arm64" ? "arm64" : "x64";
  const asset = L.assetName("b1", plat, arch);
  fs.writeFileSync(manifest, `tag b1\n${L.sha256Buf(gz)} ${gz.length} ${asset}\n`);
  const url = L.RELEASE_BASE + "b1/" + asset;
  const r = await L.prepareLlama({ manifestPath: manifest, outDir: path.join(d, "out"), downloadDir: path.join(d, "dl"), platform: plat, arch, get: fakeGet({ [url]: { body: gz } }), log: () => {} });
  assert.ok(r.server && r.bench);
  assert.strictEqual(r.members, 6);
  assert.deepStrictEqual(fs.readdirSync(path.join(d, "dl")), [], "the archive is removed after the extraction");
});
test("TEETH: prepareLlama with a package whose hash is not the manifest's extracts NOTHING", async () => {
  const d = tmp();
  const gz = good();
  const plat = "linux", arch = "x64", asset = L.assetName("b1", plat, arch);
  fs.writeFileSync(path.join(d, "m.txt"), `tag b1\n${"0".repeat(64)} ${gz.length} ${asset}\n`);
  await assert.rejects(L.prepareLlama({ manifestPath: path.join(d, "m.txt"), outDir: path.join(d, "out"), downloadDir: path.join(d, "dl"), platform: plat, arch, get: fakeGet({ [L.RELEASE_BASE + "b1/" + asset]: { body: gz } }), log: () => {} }), /MISMATCH/);
  assert.ok(!fs.existsSync(path.join(d, "out")));
});
test("TEETH: prepareLlama with a hostile archive (right hash, `..` member) extracts NOTHING", async () => {
  const d = tmp();
  const gz = tar([{ name: "llama-b1/llama-server", data: "x" }, { name: "llama-b1/../../pwned", data: "x" }]);
  const plat = "linux", arch = "x64", asset = L.assetName("b1", plat, arch);
  fs.writeFileSync(path.join(d, "m.txt"), `tag b1\n${L.sha256Buf(gz)} ${gz.length} ${asset}\n`);
  await assert.rejects(L.prepareLlama({ manifestPath: path.join(d, "m.txt"), outDir: path.join(d, "out"), downloadDir: path.join(d, "dl"), platform: plat, arch, get: fakeGet({ [L.RELEASE_BASE + "b1/" + asset]: { body: gz } }), log: () => {} }), /REFUSED/);
  assert.ok(!fs.existsSync(path.join(d, "out")));
});

// ---------- llama-server driven over HTTP against a fake server (the process is a fake too)
function fakeServer(handler) {
  return new Promise((resolve) => {
    const s = http.createServer((req, res) => {
      let b = "";
      req.on("data", (c) => (b += c));
      req.on("end", () => {
        const out = handler(req.method, req.url, b ? JSON.parse(b) : undefined);
        res.writeHead(out.status || 200, { "content-type": "application/json" });
        res.end(JSON.stringify(out.body));
      });
    });
    s.listen(0, "127.0.0.1", () => resolve(s));
  });
}
function fakeProc() {
  const p = new EventEmitter();
  p.stdout = new EventEmitter();
  p.stderr = new EventEmitter();
  p.kill = () => { setImmediate(() => p.emit("exit", 0, null)); };
  return p;
}
test("LlamaServer: start waits for /health, then tokenize, apply-template, completion, chat, embeddings and rerank read the right shapes", async () => {
  const calls = [];
  const srv = await fakeServer((m, u, b) => {
    calls.push(`${m} ${u}`);
    if (u === "/health") return { body: { status: "ok" } };
    if (u === "/tokenize") return { body: { tokens: [1, 2, 3] } };
    if (u === "/apply-template") return { body: { prompt: "<s>hi" } };
    if (u === "/completion") return { body: { tokens_evaluated: 5, completion_probabilities: [{ top_logprobs: [{ id: 1, token: "a", logprob: -0.1 }, { id: 2, token: "b", logprob: -2 }] }] } };
    if (u === "/v1/chat/completions") return { body: { usage: { prompt_tokens: 7 }, choices: [{ logprobs: { content: [{ top_logprobs: [{ token: "x", logprob: -0.5, bytes: [120] }] }] } }] } };
    if (u === "/v1/embeddings") return { body: { data: [{ index: 1, embedding: [0, 1] }, { index: 0, embedding: [1, 0] }] } };
    if (u === "/v1/rerank") return { body: { results: [{ index: 1, relevance_score: 3.5 }, { index: 0, relevance_score: -2 }] } };
    return { status: 404, body: {} };
  });
  const root = tmp();
  const s = new L.LlamaServer({ bin: path.join(root, "llama-server"), root, args: ["-m", "x.gguf"], port: srv.address().port, spawnFn: () => fakeProc() });
  let args = null;
  s.opts.spawnFn = (bin, a) => { args = a; return fakeProc(); };
  await s.start({ readyMs: 5000 });
  assert.ok(args.join(" ").includes("--host 127.0.0.1"), "always bound to 127.0.0.1");
  assert.deepStrictEqual(await s.tokenize("hi"), [1, 2, 3]);
  assert.strictEqual(await s.applyTemplate([{ role: "user", content: "hi" }]), "<s>hi");
  const c = await s.completionTop("p", 2);
  assert.strictEqual(c.tokens_evaluated, 5);
  assert.deepStrictEqual(c.top.map((t) => t.lp), [-0.1, -2]);
  const ch = await s.chatTop([{ role: "user", content: "hi" }], 20);
  assert.strictEqual(ch.prompt_tokens, 7);
  assert.deepStrictEqual(ch.top[0].bytes, [120]);
  assert.deepStrictEqual(await s.embeddings(["a", "b"]), [[1, 0], [0, 1]], "ordered by index");
  assert.deepStrictEqual(await s.rerank("q", ["d0", "d1"]), [-2, 3.5], "scores by index");
  assert.ok((await s.stop()).code === 0);
  srv.close();
});
test("LlamaServer: a process that exits at start, or never answers, is reported", async () => {
  const root = tmp();
  const dead = new L.LlamaServer({ bin: path.join(root, "llama-server"), root, args: [], port: 1, spawnFn: () => { const p = fakeProc(); setImmediate(() => p.emit("exit", 1, null)); return p; } });
  await assert.rejects(dead.start({ readyMs: 3000 }), /exited at start/);
  const srv = await fakeServer(() => ({ status: 503, body: { error: "loading" } }));
  const slow = new L.LlamaServer({ bin: path.join(root, "llama-server"), root, args: [], port: srv.address().port, spawnFn: () => fakeProc() });
  await assert.rejects(slow.start({ readyMs: 1200 }), /not ready/);
  srv.close();
});
test("llama-bench output: the JSON array and the markdown table are both read; garbage is not", () => {
  const j = '[{"n_prompt":512,"n_gen":0,"avg_ts":160.5},{"n_prompt":0,"n_gen":64,"avg_ts":22.25}]';
  assert.deepStrictEqual(L.parseBenchOutput("log line\n" + j + "\n"), { pp: 160.5, tg: 22.25, pp_tokens: 512, tg_tokens: 64 });
  const md = "| model | size | params | backend | threads | test | t/s |\n| x | 1 | 1 | CPU | 4 | pp512 | 160.50 ± 1.2 |\n| x | 1 | 1 | CPU | 4 | tg64 | 22.25 ± 0.1 |\n";
  assert.deepStrictEqual(L.parseBenchOutput(md), { pp: 160.5, tg: 22.25, pp_tokens: 512, tg_tokens: 64 });
  assert.strictEqual(L.parseBenchOutput("nothing"), null);
  const be = JSON.stringify([{ backends: "MTL,BLAS|<b>", n_prompt: 512, n_gen: 0, avg_ts: 10 }]);
  assert.strictEqual(L.parseBenchOutput(be).backends, "MTL,BLASb", "the names are kept, markup is not");
});
test("runLlamaBench: refuses other binaries; reads the fake process output; reports a failure", async () => {
  const root = tmp();
  assert.throws(() => L.runLlamaBench({ bin: path.join(root, "llama-server"), root, model: "m", threads: 1 }), /llama-bench only/);
  assert.throws(() => L.runLlamaBench({ bin: path.join(root, "llama-connect"), root, model: "m", threads: 1 }), /remote-connection/);
  let args = null;
  const mk = (out, code) => (bin, a) => { args = a; const p = fakeProc(); setImmediate(() => { p.stdout.emit("data", out); p.emit("close", code); }); return p; };
  const ok = await L.runLlamaBench({ bin: path.join(root, "llama-bench"), root, model: "m.gguf", threads: 3, spawnFn: mk('[{"n_prompt":512,"n_gen":0,"avg_ts":100},{"n_prompt":0,"n_gen":64,"avg_ts":10}]', 0) });
  assert.ok(ok.ok && ok.pp === 100 && ok.tg === 10);
  assert.deepStrictEqual(args.slice(0, 8), ["-m", "m.gguf", "-t", "3", "-p", "512", "-n", "64"]);
  const bad = await L.runLlamaBench({ bin: path.join(root, "llama-bench"), root, model: "m.gguf", threads: 3, spawnFn: mk("", 1) });
  assert.strictEqual(bad.ok, false);
});
