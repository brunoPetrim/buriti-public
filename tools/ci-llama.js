// Driver code for the llama.cpp comparison workflows (compare-llama-*.yml, D164): download the ONE reviewed llama.cpp package, verify it,
// extract it safely, and drive `llama-server` / `llama-bench` over 127.0.0.1. Node only, no packages.
//
// Rules this file enforces (owner decision 2026-12-04; they are also written at the top of every compare workflow):
//   1. only the build named in tools/llama-cpp-ci-manifest.txt (tag b13683) is ever used;
//   2. downloaded from the official GitHub release over https and verified by SHA-256 AND size against that manifest BEFORE the archive is
//      read: a different value = refuse and delete the file;
//   3. the tar members are listed before anything is written: an absolute path, a `..` segment, a link that leaves the folder, a hard link,
//      a device or a fifo = refuse; the package is extracted into a NEW EMPTY directory;
//   4. only `llama-server` and `llama-bench` are ever started (`llama-connect`, a remote-connection tool, and every other binary of the
//      package are refused by name), always bound to 127.0.0.1;
//   5. (the workflows) read-only permissions, no secrets, no cache, no artifact upload.
// The functions are exported for tools/ci-llama.test.js and tools/ci-compare.js.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const crypto = require("crypto");
const https = require("https");
const net = require("net");
const { spawn } = require("child_process");

const ALLOWED_BINARIES = new Set(["llama-server", "llama-bench"]);
const NEVER_BINARIES = ["llama-connect"]; // named here only so that a refusal can say why
const RELEASE_BASE = "https://github.com/ggml-org/llama.cpp/releases/download/";
const MAX_TAR_BYTES = 1.5 * 1024 ** 3; // uncompressed
const MAX_ENTRIES = 5000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- the manifest
function parseManifest(text) {
  const out = { tag: null, files: {} };
  for (const raw of String(text).split(/\r?\n/)) {
    const l = raw.trim();
    if (!l || l.startsWith("#")) continue;
    let m;
    if ((m = /^tag\s+(b\d{1,7})$/.exec(l))) { out.tag = m[1]; continue; }
    if ((m = /^([0-9a-f]{64})\s+(\d+)\s+(llama-b\d+-bin-[A-Za-z0-9._-]+\.tar\.gz)$/.exec(l))) { out.files[m[3]] = { sha256: m[1], bytes: +m[2] }; continue; }
    throw new Error("llama.cpp manifest: unreadable line: " + l.slice(0, 80));
  }
  if (!out.tag) throw new Error("llama.cpp manifest: no `tag` line");
  const names = Object.keys(out.files);
  if (!names.length) throw new Error("llama.cpp manifest: no file line");
  for (const n of names) if (!n.startsWith(`llama-${out.tag}-bin-`)) throw new Error(`llama.cpp manifest: ${n} does not belong to the tag ${out.tag}`);
  return out;
}

// the three platforms the workflows use
function assetName(tag, platform = process.platform, arch = process.arch) {
  if (platform === "linux" && arch === "x64") return `llama-${tag}-bin-ubuntu-x64.tar.gz`;
  if (platform === "linux" && arch === "arm64") return `llama-${tag}-bin-ubuntu-arm64.tar.gz`;
  if (platform === "darwin" && arch === "arm64") return `llama-${tag}-bin-macos-arm64.tar.gz`;
  throw new Error(`no reviewed llama.cpp package for ${platform}/${arch}`);
}

// ---------------------------------------------------------------- download with SHA-256
const sha256Buf = (b) => crypto.createHash("sha256").update(b).digest("hex");
function sha256File(p) {
  return new Promise((res, rej) => {
    const h = crypto.createHash("sha256");
    fs.createReadStream(p).on("data", (c) => h.update(c)).on("end", () => res(h.digest("hex"))).on("error", rej);
  });
}

function checkUrl(url, { hostSuffixes } = {}) {
  let u;
  try { u = new URL(url); } catch (_) { throw new Error("refused: not a URL: " + String(url).slice(0, 80)); }
  if (u.protocol !== "https:") throw new Error("refused: not an https URL: " + u.protocol + "//" + u.host);
  if (hostSuffixes && !hostSuffixes.some((s) => u.hostname === s || u.hostname.endsWith("." + s))) throw new Error("refused: host not allowed: " + u.hostname);
  return u;
}

// default transport: one https GET, no automatic redirect (downloadVerified follows them itself so that every hop is checked)
function httpsGet(url, { timeoutMs = 60000 } = {}) {
  return new Promise((resolve, reject) => {
    const req = https.get(url, { headers: { "User-Agent": "buriti-ci-compare", Accept: "*/*" }, timeout: timeoutMs }, (res) => resolve({ status: res.statusCode, headers: res.headers, stream: res }));
    req.on("timeout", () => req.destroy(new Error("timeout")));
    req.on("error", reject);
  });
}

// Downloads `url` to `dest`, refusing it unless size and SHA-256 equal `expect`. `hostSuffixes` limits the first URL only (the CDN a
// redirect points to is checked for https, and the hash is what protects the content). `get` is injectable for the tests.
// HTTP 429 and 5xx are transient (2026-12-21: Hugging Face answered 429 to a whole job of the compare-llama-dense run and nothing was compared):
// the GET is repeated up to `retries` times, waiting the Retry-After seconds (at most 120) or 5, 15, 45, 90 s. `sleepFn` is injectable for the tests.
const TRANSIENT = [429, 500, 502, 503, 504];
async function getWithRetry(get, url, opts, { retries, sleepFn, log }) {
  for (let attempt = 0; ; attempt++) {
    const res = await get(url, opts);
    if (!TRANSIENT.includes(res.status) || attempt >= retries) return res;
    if (res.stream) res.stream.resume();
    const ra = Number(res.headers && res.headers["retry-after"]);
    const wait = Number.isFinite(ra) && ra > 0 ? Math.min(ra, 120) : [5, 15, 45, 90][Math.min(attempt, 3)];
    log(`HTTP ${res.status} for ${path.basename(new URL(url).pathname)}; attempt ${attempt + 1} of ${retries + 1}, waiting ${wait} s`);
    await sleepFn(wait * 1000);
  }
}
async function downloadVerified(url, dest, expect, { get = httpsGet, maxRedirects = 6, hostSuffixes, maxMs = 30 * 60000, log = () => {}, retries = 4, sleepFn = sleep } = {}) {
  if (!/^[0-9a-f]{64}$/.test(expect.sha256 || "")) throw new Error("refused: no valid SHA-256 for " + path.basename(dest));
  // the size is known for the models and the llama.cpp package; a manifest that has only hashes (tools/mlx-bf16-manifest.txt) gives `maxBytes` instead
  const cap = Number.isInteger(expect.bytes) && expect.bytes > 0 ? expect.bytes : expect.maxBytes;
  if (!Number.isInteger(cap) || cap <= 0) throw new Error("refused: no valid size for " + path.basename(dest));
  checkUrl(url, { hostSuffixes });
  const part = dest + ".part";
  try { fs.unlinkSync(part); } catch (_) {}
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const t0 = Date.now();
  let cur = url;
  let res = null;
  for (let hop = 0; hop <= maxRedirects; hop++) {
    checkUrl(cur);
    res = await getWithRetry(get, cur, { timeoutMs: 60000 }, { retries, sleepFn, log });
    if ([301, 302, 303, 307, 308].includes(res.status) && res.headers.location) {
      res.stream.resume();
      cur = new URL(res.headers.location, cur).href;
      continue;
    }
    break;
  }
  if (!res || res.status !== 200) { if (res && res.stream) res.stream.resume(); throw new Error(`download failed: HTTP ${res ? res.status : "?"} for ${path.basename(dest)}`); }
  const h = crypto.createHash("sha256");
  let n = 0;
  const fd = fs.openSync(part, "w");
  try {
    await new Promise((ok, bad) => {
      res.stream.on("data", (c) => {
        n += c.length;
        if (n > cap) { res.stream.destroy(new Error(`refused: more than the ${cap} bytes expected`)); return; }
        if (Date.now() - t0 > maxMs) { res.stream.destroy(new Error("download took too long")); return; }
        h.update(c);
        fs.writeSync(fd, c);
      });
      res.stream.on("end", ok);
      res.stream.on("error", bad);
      res.stream.on("aborted", () => bad(new Error("connection closed early")));
    });
  } catch (e) {
    try { fs.closeSync(fd); } catch (_) {}
    try { fs.unlinkSync(part); } catch (_) {}
    throw e;
  }
  fs.closeSync(fd);
  const got = h.digest("hex");
  if ((expect.bytes && n !== expect.bytes) || got !== expect.sha256) {
    try { fs.unlinkSync(part); } catch (_) {}
    throw new Error(`SHA-256/size MISMATCH for ${path.basename(dest)}: wanted ${expect.sha256} (${expect.bytes} bytes), got ${got} (${n} bytes). The file was deleted and is NOT used.`);
  }
  fs.renameSync(part, dest);
  log(`verified ${path.basename(dest)} (${n} bytes, ${got})`);
  return { bytes: n, sha256: got, seconds: Math.round((Date.now() - t0) / 100) / 10 };
}

// ---------------------------------------------------------------- tar: list first, refuse, then extract
const octal = (b) => {
  if (b[0] & 0x80) { // base-256 (GNU) for big sizes
    let v = 0;
    for (let i = 1; i < b.length; i++) v = v * 256 + b[i];
    return v;
  }
  const s = b.toString("latin1").replace(/\0.*$/, "").trim();
  return s ? parseInt(s, 8) : 0;
};
const cstr = (b) => b.toString("utf8").replace(/\0.*$/s, "");

function parseTar(raw) {
  const entries = [];
  let off = 0, pendingPath = null, pendingLink = null;
  while (off + 512 <= raw.length) {
    const h = raw.subarray(off, off + 512);
    if (h.every((x) => x === 0)) break;
    // checksum: the sum of the header bytes with the checksum field taken as spaces
    let sum = 0;
    for (let i = 0; i < 512; i++) sum += i >= 148 && i < 156 ? 32 : h[i];
    if (sum !== octal(h.subarray(148, 156))) throw new Error("tar: bad header checksum at offset " + off);
    const type = String.fromCharCode(h[156] || 48);
    const size = octal(h.subarray(124, 136));
    const mode = octal(h.subarray(100, 108));
    let name = cstr(h.subarray(0, 100));
    const magic = cstr(h.subarray(257, 263));
    if (magic.startsWith("ustar")) { const prefix = cstr(h.subarray(345, 500)); if (prefix) name = prefix + "/" + name; }
    let linkname = cstr(h.subarray(157, 257));
    const dataStart = off + 512;
    const dataEnd = dataStart + size;
    if (dataEnd > raw.length) throw new Error("tar: entry runs past the end of the archive: " + name.slice(0, 80));
    off = dataStart + Math.ceil(size / 512) * 512;
    if (type === "x") { // pax extended header for the next entry
      for (const m of raw.subarray(dataStart, dataEnd).toString("utf8").matchAll(/(\d+) (path|linkpath)=([^\n]*)\n/g)) { if (m[2] === "path") pendingPath = m[3]; else pendingLink = m[3]; }
      continue;
    }
    if (type === "g") continue;
    if (type === "L") { pendingPath = cstr(raw.subarray(dataStart, dataEnd)); continue; }
    if (type === "K") { pendingLink = cstr(raw.subarray(dataStart, dataEnd)); continue; }
    if (pendingPath !== null) { name = pendingPath; pendingPath = null; }
    if (pendingLink !== null) { linkname = pendingLink; pendingLink = null; }
    entries.push({ name, type, size, mode, linkname, dataStart, dataEnd });
    if (entries.length > MAX_ENTRIES) throw new Error("tar: more than " + MAX_ENTRIES + " members");
  }
  return entries;
}

// Returns the list of reasons to refuse (empty = fine). Pure, so the tests can feed it hostile names.
function tarProblems(entries) {
  const bad = [];
  let total = 0;
  for (const e of entries) {
    const n = e.name;
    const q = JSON.stringify(n.slice(0, 120));
    if (!n) { bad.push("empty member name"); continue; }
    if (n.includes("\0") || n.includes("\\")) bad.push(`${q}: NUL or backslash in the name`);
    if (n.startsWith("/") || /^[A-Za-z]:/.test(n)) bad.push(`${q}: absolute path`);
    if (n.split("/").includes("..")) bad.push(`${q}: contains a ".." segment`);
    if (e.type === "0" || e.type === "\0") total += e.size;
    else if (e.type === "5") { /* directory */ }
    else if (e.type === "2") {
      const t = e.linkname;
      if (!t) bad.push(`${q}: symbolic link without a target`);
      else if (t.startsWith("/") || /^[A-Za-z]:/.test(t) || t.includes("\\") || t.includes("\0")) bad.push(`${q}: link target is absolute or unsafe: ${JSON.stringify(t.slice(0, 80))}`);
      else {
        const r = path.posix.normalize(path.posix.join(path.posix.dirname(n), t));
        if (r === ".." || r.startsWith("../")) bad.push(`${q}: link ${JSON.stringify(t)} leaves the extraction folder`);
      }
    } else if (e.type === "1") bad.push(`${q}: hard link (refused)`);
    else bad.push(`${q}: member type ${JSON.stringify(e.type)} (device, fifo or unknown) is refused`);
  }
  if (total > MAX_TAR_BYTES) bad.push("the files add up to more than " + MAX_TAR_BYTES + " bytes");
  return bad;
}

function gunzipTar(gz) {
  return zlib.gunzipSync(gz, { maxOutputLength: MAX_TAR_BYTES + 64 * 1024 * 1024 });
}

// List the members of a .tar.gz buffer (nothing is written). Throws when a member must be refused.
function listTarGz(gz) {
  const raw = gunzipTar(gz);
  const entries = parseTar(raw);
  const bad = tarProblems(entries);
  if (bad.length) throw new Error("the archive was REFUSED, nothing was extracted:\n  " + bad.slice(0, 20).join("\n  "));
  return entries.map((e) => ({ name: e.name, type: e.type, size: e.size, mode: e.mode, linkname: e.linkname }));
}

// Extract into a NEW EMPTY directory. The members are listed and checked first (tarProblems); a symbolic link that was created earlier is
// never used as a parent of a later member.
function extractTarGz(gz, dest) {
  const raw = gunzipTar(gz);
  const entries = parseTar(raw);
  const bad = tarProblems(entries);
  if (bad.length) throw new Error("the archive was REFUSED, nothing was extracted:\n  " + bad.slice(0, 20).join("\n  "));
  if (fs.existsSync(dest)) {
    if (!fs.statSync(dest).isDirectory() || fs.readdirSync(dest).length) throw new Error("refused: the extraction folder exists and is not empty");
  } else fs.mkdirSync(dest, { recursive: true });
  const root = path.resolve(dest);
  const links = new Set();
  let files = 0, skippedLinks = 0;
  for (const e of entries) {
    const segs = e.name.split("/").filter((s) => s && s !== ".");
    if (!segs.length) continue;
    for (let i = 1; i < segs.length; i++) if (links.has(segs.slice(0, i).join("/"))) throw new Error("refused: a member goes through a symbolic link: " + e.name.slice(0, 80));
    const target = path.resolve(root, ...segs);
    if (target !== root && !target.startsWith(root + path.sep)) throw new Error("refused: member outside the folder: " + e.name.slice(0, 80));
    if (e.type === "5") { fs.mkdirSync(target, { recursive: true }); continue; }
    fs.mkdirSync(path.dirname(target), { recursive: true });
    if (e.type === "2") {
      try { fs.symlinkSync(e.linkname, target); } catch (err) {
        // only the developer's Windows lacks the privilege; the runners (Linux, macOS) never take this branch
        if (process.platform === "win32" && err.code === "EPERM") { skippedLinks++; links.add(segs.join("/")); continue; }
        throw err;
      }
      links.add(segs.join("/"));
      continue;
    }
    fs.writeFileSync(target, raw.subarray(e.dataStart, e.dataEnd), { flag: "wx", mode: e.mode & 0o111 ? 0o755 : 0o644 });
    files++;
  }
  return { files, entries: entries.length, root, skipped_links: skippedLinks };
}

// Walks the extracted folder (depth <= 3) for the regular file with this exact name (`.exe` tolerated on Windows).
function findBinary(root, name) {
  const want = new Set([name, name + ".exe"]);
  const walk = (d, depth) => {
    let ls = [];
    try { ls = fs.readdirSync(d, { withFileTypes: true }); } catch (_) { return null; }
    for (const e of ls) if (e.isFile() && want.has(e.name)) return path.join(d, e.name);
    if (depth < 3) for (const e of ls) if (e.isDirectory()) { const r = walk(path.join(d, e.name), depth + 1); if (r) return r; }
    return null;
  };
  return walk(root, 0);
}

// The single gate through which a binary of the package is started.
function checkBinary(binPath, root) {
  const base = path.basename(binPath).replace(/\.exe$/i, "");
  if (NEVER_BINARIES.includes(base)) throw new Error(`refused: ${base} is a remote-connection tool and is never run`);
  if (!ALLOWED_BINARIES.has(base)) throw new Error(`refused: only ${[...ALLOWED_BINARIES].join(" and ")} may be run, not ${base}`);
  if (root) {
    const r = path.resolve(root), b = path.resolve(binPath);
    if (!b.startsWith(r + path.sep)) throw new Error("refused: the binary is not inside the verified package folder");
  }
  return base;
}

function checkArgs(args) {
  for (const a of args) {
    const s = String(a);
    if (/^--?host(=|$)/.test(s) || /^--?rpc(=|$)/.test(s) || /^--api-key/.test(s)) throw new Error("refused: argument not allowed: " + s.slice(0, 30));
  }
}

// Download + verify + list + extract. Returns the folder and the two binaries. `get` is injectable for tests.
async function prepareLlama({ manifestPath, outDir, downloadDir, platform = process.platform, arch = process.arch, get, log = console.log }) {
  const man = parseManifest(fs.readFileSync(manifestPath, "utf8"));
  const name = assetName(man.tag, platform, arch);
  const want = man.files[name];
  if (!want) throw new Error(`the manifest has no entry for ${name}`);
  const gzPath = path.join(downloadDir, name);
  const url = RELEASE_BASE + man.tag + "/" + name;
  log(`llama.cpp ${man.tag}: downloading ${name} (expected ${want.bytes} bytes, SHA-256 ${want.sha256})`);
  const dl = await downloadVerified(url, gzPath, want, { get, hostSuffixes: ["github.com"], log });
  const gz = fs.readFileSync(gzPath);
  if (sha256Buf(gz) !== want.sha256) throw new Error("the SHA-256 changed between the download and the read: refused");
  const listed = listTarGz(gz);
  log(`listed ${listed.length} members; no absolute path, no "..", no link out of the folder, no hard link, no device`);
  const ex = extractTarGz(gz, outDir);
  try { fs.unlinkSync(gzPath); } catch (_) {}
  const server = findBinary(outDir, "llama-server");
  const bench = findBinary(outDir, "llama-bench");
  if (!server || !bench) throw new Error("the package has no llama-server or no llama-bench");
  return { tag: man.tag, asset: name, sha256: want.sha256, bytes: want.bytes, download_seconds: dl.seconds, members: listed.length, files: ex.files, root: path.resolve(outDir), server, bench };
}

// ---------------------------------------------------------------- driving llama-server and llama-bench (127.0.0.1 only)
const freePort = () => new Promise((res, rej) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });

class LlamaServer {
  // opts: { bin, root, args (model and options; never --host), port, env, logFile }
  constructor(opts) {
    this.opts = opts;
    this.name = checkBinary(opts.bin, opts.root);
    if (this.name !== "llama-server") throw new Error("LlamaServer runs llama-server only");
    checkArgs(opts.args || []);
    this.port = opts.port || 0;
    this.out = "";
    this.exited = null;
  }
  get base() { return `http://127.0.0.1:${this.port}`; }
  async start({ readyMs = 240000 } = {}) {
    if (!this.port) this.port = await freePort();
    const args = [...this.opts.args, "--host", "127.0.0.1", "--port", String(this.port)];
    const dir = path.dirname(this.opts.bin);
    const env = { ...process.env, ...(this.opts.env || {}), LD_LIBRARY_PATH: dir + (process.env.LD_LIBRARY_PATH ? ":" + process.env.LD_LIBRARY_PATH : ""), DYLD_LIBRARY_PATH: dir };
    this.proc = (this.opts.spawnFn || spawn)(this.opts.bin, args, { env, cwd: dir, stdio: ["ignore", "pipe", "pipe"] });
    const add = (d) => { this.out += d; if (this.out.length > 400000) this.out = this.out.slice(-200000); };
    this.proc.stdout.on("data", add);
    this.proc.stderr.on("data", add);
    this.proc.on("exit", (code, sig) => { this.exited = { code, signal: sig }; });
    this.proc.on("error", (e) => { this.out += "\n[spawn error] " + e.message; this.exited = { code: null, signal: "spawn-error" }; });
    const t0 = Date.now();
    while (Date.now() - t0 < readyMs) {
      if (this.exited) throw new Error("llama-server exited at start: " + JSON.stringify(this.exited) + " " + this.tail(300));
      try {
        const r = await fetch(this.base + "/health", { signal: AbortSignal.timeout(2000) });
        if (r.status === 200) { this.ready_seconds = Math.round((Date.now() - t0) / 100) / 10; return this; }
      } catch (_) {}
      await sleep(500);
    }
    await this.stop();
    throw new Error("llama-server was not ready in " + readyMs / 1000 + " s: " + this.tail(300));
  }
  tail(n = 400) { return this.out.replace(/\s+/g, " ").slice(-n); }
  async json(method, p, body, { timeoutMs = 300000 } = {}) {
    const r = await fetch(this.base + p, { method, headers: body === undefined ? {} : { "content-type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });
    const t = await r.text();
    let j = null;
    try { j = JSON.parse(t); } catch (_) {}
    if (!r.ok) throw new Error(`llama-server ${method} ${p}: HTTP ${r.status} ${t.slice(0, 160)}`);
    return j;
  }
  async tokenize(content, { addSpecial = false, parseSpecial = false } = {}) {
    const j = await this.json("POST", "/tokenize", { content, add_special: addSpecial, parse_special: parseSpecial });
    return j.tokens;
  }
  // `kwargs` (optional): the chat_template_kwargs of the request, for example { enable_thinking: false }. Absent = the server's default
  // (thinking ON in llama-server b13683: the Gemma 4 template then writes a `<|think|>` system turn; compare-llama-big #3, 2027-01-02).
  async applyTemplate(messages, kwargs) { return (await this.json("POST", "/apply-template", kwargs ? { messages, chat_template_kwargs: kwargs } : { messages })).prompt; }
  // next-token probabilities of a text prompt: [{key, token, lp}] (the shape of /completion `n_probs`, as compare-logits.ps1 reads it)
  async completionTop(prompt, n = 10) {
    const j = await this.json("POST", "/completion", { prompt, n_predict: 1, n_probs: n, temperature: 0, cache_prompt: false });
    const cp = j && j.completion_probabilities && j.completion_probabilities[0];
    const top = cp && (cp.top_logprobs || cp.top_probs || cp.probs);
    if (!Array.isArray(top)) throw new Error("llama-server /completion: no top probabilities in the answer");
    return { tokens_evaluated: j.tokens_evaluated, top: top.map((t) => ({ token: t.token !== undefined ? t.token : t.tok_str, bytes: t.bytes, lp: t.logprob !== undefined ? t.logprob : Math.log(t.prob) })) };
  }
  // chat prompt (the server applies the model's template): the logprobs of the first generated token, OpenAI shape
  async chatTop(messages, top = 20, kwargs) {
    const j = await this.json("POST", "/v1/chat/completions", { messages, max_tokens: 1, temperature: 0, logprobs: true, top_logprobs: top, cache_prompt: false, ...(kwargs ? { chat_template_kwargs: kwargs } : {}) });
    const c = j && j.choices && j.choices[0] && j.choices[0].logprobs && j.choices[0].logprobs.content && j.choices[0].logprobs.content[0];
    if (!c || !Array.isArray(c.top_logprobs)) throw new Error("llama-server /v1/chat/completions: no top_logprobs in the answer");
    return { prompt_tokens: j.usage && j.usage.prompt_tokens, top: c.top_logprobs.map((t) => ({ token: t.token, bytes: t.bytes, lp: t.logprob })) };
  }
  async embeddings(inputs) {
    const j = await this.json("POST", "/v1/embeddings", { input: inputs });
    return j.data.slice().sort((a, b) => a.index - b.index).map((d) => d.embedding);
  }
  async rerank(query, documents) {
    const j = await this.json("POST", "/v1/rerank", { query, documents });
    const rs = j.results || [];
    const scores = new Array(documents.length).fill(null);
    for (const r of rs) scores[r.index] = r.relevance_score;
    return scores;
  }
  async stop() {
    if (!this.proc || this.exited) return this.exited;
    try { this.proc.kill("SIGTERM"); } catch (_) {}
    for (let i = 0; i < 50 && !this.exited; i++) await sleep(100);
    if (!this.exited) { try { this.proc.kill("SIGKILL"); } catch (_) {} for (let i = 0; i < 30 && !this.exited; i++) await sleep(100); }
    return this.exited;
  }
}

// one llama-bench run: prompt processing (pp) and token generation (tg) in tokens per second. Output as JSON; the markdown table is the fallback.
function parseBenchOutput(text) {
  const t = String(text);
  const i = t.indexOf("["), j = t.lastIndexOf("]");
  if (i >= 0 && j > i) {
    try {
      const arr = JSON.parse(t.slice(i, j + 1));
      const r = { pp: null, tg: null, pp_tokens: null, tg_tokens: null };
      for (const e of arr) {
        if (e.n_prompt > 0 && !e.n_gen) { r.pp = e.avg_ts; r.pp_tokens = e.n_prompt; }
        else if (e.n_gen > 0 && !e.n_prompt) { r.tg = e.avg_ts; r.tg_tokens = e.n_gen; }
      }
      // the back ends the package registered besides its CPU one ("BLAS" is Apple's Accelerate on macOS): present, which is not proof of use
      const be = arr.map((e) => e.backends).find((x) => typeof x === "string" && x);
      if (be) r.backends = be.replace(/[^\w ,.+-]/g, "").slice(0, 80);
      if (r.pp !== null || r.tg !== null) return r;
    } catch (_) {}
  }
  const pp = /pp(\d+)\s*\|\s*([\d.]+)/.exec(t), tg = /tg(\d+)\s*\|\s*([\d.]+)/.exec(t);
  if (!pp && !tg) return null;
  return { pp: pp ? +pp[2] : null, tg: tg ? +tg[2] : null, pp_tokens: pp ? +pp[1] : null, tg_tokens: tg ? +tg[1] : null };
}

function runLlamaBench({ bin, root, model, threads, pp = 512, tg = 64, reps = 1, extra = [], timeoutMs = 900000, spawnFn = spawn }) {
  const name = checkBinary(bin, root);
  if (name !== "llama-bench") throw new Error("runLlamaBench runs llama-bench only");
  checkArgs(extra);
  const dir = path.dirname(bin);
  const args = ["-m", model, "-t", String(threads), "-p", String(pp), "-n", String(tg), "-r", String(reps), "-o", "json", ...extra];
  return new Promise((resolve) => {
    const proc = spawnFn(bin, args, { cwd: dir, env: { ...process.env, LD_LIBRARY_PATH: dir, DYLD_LIBRARY_PATH: dir }, stdio: ["ignore", "pipe", "pipe"] });
    let out = "", err = "";
    proc.stdout.on("data", (d) => (out += d));
    proc.stderr.on("data", (d) => { err += d; if (err.length > 100000) err = err.slice(-50000); });
    const timer = setTimeout(() => { try { proc.kill("SIGKILL"); } catch (_) {} }, timeoutMs);
    proc.on("error", (e) => { clearTimeout(timer); resolve({ ok: false, why: "could not start: " + e.message }); });
    proc.on("close", (code) => {
      clearTimeout(timer);
      const r = parseBenchOutput(out);
      if (code === 0 && r && r.pp !== null && r.tg !== null) resolve({ ok: true, ...r });
      else resolve({ ok: false, code, why: `llama-bench exit ${code}: ${(err || out).replace(/\s+/g, " ").slice(-240)}` });
    });
  });
}

module.exports = {
  ALLOWED_BINARIES, NEVER_BINARIES, RELEASE_BASE, parseManifest, assetName, checkUrl, httpsGet, downloadVerified, sha256File, sha256Buf,
  parseTar, tarProblems, listTarGz, extractTarGz, findBinary, checkBinary, checkArgs, prepareLlama, LlamaServer, parseBenchOutput, runLlamaBench, freePort, sleep,
};

// ---------------------------------------------------------------- command line
if (require.main === module) {
  const a = process.argv.slice(2);
  const arg = (n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] ? a[i + 1] : d; };
  (async () => {
    if (a[0] === "prepare") {
      const out = arg("out");
      if (!out) throw new Error("usage: prepare --out <new empty folder> [--manifest tools/llama-cpp-ci-manifest.txt] [--download-dir <folder>]");
      const dl = arg("download-dir", fs.mkdtempSync(path.join(os.tmpdir(), "llama-dl-")));
      const r = await prepareLlama({ manifestPath: arg("manifest", path.join(__dirname, "llama-cpp-ci-manifest.txt")), outDir: out, downloadDir: dl });
      console.log(JSON.stringify(r));
    } else if (a[0] === "list") {
      for (const e of listTarGz(fs.readFileSync(a[1]))) console.log(e.type, e.size, e.name + (e.linkname ? " -> " + e.linkname : ""));
    } else if (a[0] === "check-manifest") {
      const m = parseManifest(fs.readFileSync(arg("manifest", path.join(__dirname, "llama-cpp-ci-manifest.txt")), "utf8"));
      console.log(JSON.stringify(m));
    } else { console.error("usage: node tools/ci-llama.js prepare|list|check-manifest ..."); process.exit(2); }
  })().catch((e) => { console.error("ci-llama: " + e.message); process.exit(1); });
}
