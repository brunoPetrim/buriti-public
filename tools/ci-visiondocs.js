// validate-vision-docs (D163): three checks of the real program over its own HTTP API, with node only (no package, no browser):
//   1. vision smoke: SmolVLM 500M in the own engine answers a question about an image made by this script (a red square on white,
//      a PNG written with node's zlib). Two real routes: `POST /v1/chat/completions` with the PNG as a base64 data URL (the PNG is
//      decoded by the program's isolated child process, D103) and `POST /api/chat` with 512x512 RGB tiles (what the page sends:
//      the BROWSER decodes images, the server never does on that route, D58/D59; here node decodes its own PNG as a stand-in for
//      the browser, so that is NOT a browser test). A control image (green) must not get the red answer.
//   2. document search end to end: a synthetic corpus (tools/ci-docs-corpus.js, 8 files, 30 questions) indexed by words only and
//      with Qwen3-Embedding 0.6B, every answerable question asked, hit rates reported like D134/D142 (right file / fact inside the
//      top-1, top-2 and top-4 passages) next to the Windows numbers of D142 (another corpus: an order of magnitude, not a match).
//   3. the documents watcher (D148) on the real file system: files added, changed and removed in a watched folder are noticed by
//      the walk (`stale`), the update picks them up, and the real background loop (interval of the machine + one 30 s tick) does
//      too. A runner has no battery: the battery rule is read from the program and from /sys/class/power_supply.
// The program downloads both models itself through `POST /api/catalog/download` (it checks the SHA-256; this script checks the
// size and, against src/catalog/data.json, the hash again). Own program only: nothing third-party is started. Manual workflow only.
//
//   node tools/ci-visiondocs.js [--bin target/debug/buriti] [--out ci-out] [--parts vision,docs,watcher] [--catalog-src src/catalog/data.json] [--diag-image]
//        [--watch-wait-min 25] [--download-timeout-min 25] [--home <folder> --allow-installed]   (the last two: local dry runs only)
// Output: <out>/vision-docs.json (report section `vision_docs`). Exit code 0 when every step passed, 1 otherwise.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const CATALOG = require("./catalog-data.js");
const zlib = require("zlib");
const crypto = require("crypto");
const smoke = require("./app-smoke");
const { expandList } = require("./ci-list");
const ALL_PARTS = ["vision", "docs", "watcher"];
const resolveParts = (raw) => new Set(expandList(raw || ALL_PARTS.join(","), { all: ALL_PARTS, re: /,/ }).items); // `all` (any case, also inside the list) = every part
const corpus = require("./ci-docs-corpus");

const SCHEMA = "buriti-vision-docs/1";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const exists = (p) => { try { return fs.statSync(p).isFile(); } catch (_) { return false; } };

// what D142 measured on Windows with the T4 corpus (25 answerable questions): [right file, fact in the passages]
const WINDOWS_D142 = {
  source: "D142 addendum (Windows CPU, T4 corpus of 8 files incl. DOCX and PDF, 82 passages): ANOTHER corpus, so only an order of magnitude",
  answerable: 25,
  qwen3_embedding_0_6b: { top1: [19, 15], top2: [23, 22], top4: [25, 23] },
  words_only: { top1: [17, 13], top2: [21, 17], top4: [24, 21] },
};

// ---------------------------------------------------------------- PNG made and read with node's zlib (no package)
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(buf) { let c = 0xffffffff; for (const b of buf) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function chunk(type, data) {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "latin1"), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
// `shape` = "square" | "disc" painted in `rgb` on white, covering the middle half of the picture
function makeImage(size, rgb, shape = "square") {
  const px = Buffer.alloc(size * size * 3, 255);
  const lo = Math.floor(size / 4), hi = Math.floor((size * 3) / 4), c = size / 2, r = size / 4;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const inside = shape === "disc" ? (x - c) ** 2 + (y - c) ** 2 <= r * r : x >= lo && x < hi && y >= lo && y < hi;
    if (inside) { const o = (y * size + x) * 3; px[o] = rgb[0]; px[o + 1] = rgb[1]; px[o + 2] = rgb[2]; }
  }
  return { size, rgb: px };
}
function encodePng(img) {
  const { size, rgb } = img;
  const raw = Buffer.alloc(size * (size * 3 + 1));
  for (let y = 0; y < size; y++) { raw[y * (size * 3 + 1)] = 0; rgb.copy(raw, y * (size * 3 + 1) + 1, y * size * 3, (y + 1) * size * 3); }
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(size, 0); ihdr.writeUInt32BE(size, 4); ihdr[8] = 8; ihdr[9] = 2; // 8 bit, truecolour
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", zlib.deflateSync(raw, { level: 9 })), chunk("IEND", Buffer.alloc(0))]);
}
// reads only what encodePng writes (8-bit RGB, filter 0): the stand-in for the browser's decoder on the tile route
function decodePng(buf) {
  if (buf.subarray(0, 8).toString("hex") !== "89504e470d0a1a0a") throw new Error("not a PNG");
  let off = 8, w = 0, h = 0; const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off), type = buf.toString("latin1", off + 4, off + 8), data = buf.subarray(off + 8, off + 8 + len);
    if (crc32(buf.subarray(off + 4, off + 8 + len)) !== buf.readUInt32BE(off + 8 + len)) throw new Error("bad CRC in " + type);
    if (type === "IHDR") { w = data.readUInt32BE(0); h = data.readUInt32BE(4); if (data[8] !== 8 || data[9] !== 2) throw new Error("only 8-bit RGB"); }
    if (type === "IDAT") idat.push(data);
    off += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idat));
  const rgb = Buffer.alloc(w * h * 3);
  for (let y = 0; y < h; y++) { if (raw[y * (w * 3 + 1)] !== 0) throw new Error("only filter 0"); raw.copy(rgb, y * w * 3, y * (w * 3 + 1) + 1, (y + 1) * (w * 3 + 1)); }
  return { width: w, height: h, rgb };
}
// nearest-neighbour to the tile size the engine declares (a stand-in for the browser's canvas)
function toTile(img, tile) {
  const src = img.rgb, n = img.width;
  if (n === tile && img.height === tile) return Buffer.from(src);
  const out = Buffer.alloc(tile * tile * 3);
  for (let y = 0; y < tile; y++) for (let x = 0; x < tile; x++) { const sx = Math.floor((x * n) / tile), sy = Math.floor((y * img.height) / tile); src.copy(out, (y * tile + x) * 3, (sy * n + sx) * 3, (sy * n + sx) * 3 + 3); }
  return out;
}

// ---------------------------------------------------------------- scoring of the document search
// the context of a query answer is "Passage n, from the file \"NAME\" (part p of q):\n```\nbody\n```" blocks in rank order (since the
// 2026-12-09 rewrite; the older "[n] file: NAME (part p of q)" label is still read, for runs against an older build)
function parseBlocks(context) {
  const re = /^(?:\[(\d+)\] file: (.+?) \(part (\d+) of (\d+)\)|Passage (\d+), from the file "(.+)" \(part (\d+) of (\d+)\):)\n(`{3,})\n([\s\S]*?)\n\9$/gm;
  const out = []; let m;
  while ((m = re.exec(context))) out.push(m[1] ? { rank: +m[1], file: m[2], part: +m[3], of: +m[4], text: m[10] } : { rank: +m[5], file: m[6], part: +m[7], of: +m[8], text: m[10] });
  return out;
}
// one answerable question against the top-k passages; blocks come from parseBlocks
function scoreAt(q, blocks, k) {
  const top = blocks.slice(0, k);
  return { file: top.some((b) => b.file === q.file), fact: top.length > 0 && corpus.hasFact(top.map((b) => b.text).join("\n"), q.facts) };
}
const KS = [1, 2, 4];
function tally(rows) {
  const out = { answerable: rows.length, by_group: {} };
  for (const k of KS) {
    out["top" + k] = { file: rows.filter((r) => r["top" + k].file).length, fact: rows.filter((r) => r["top" + k].fact).length };
    for (const g of [...new Set(rows.map((r) => r.type))]) {
      const gs = rows.filter((r) => r.type === g);
      (out.by_group[g] = out.by_group[g] || { n: gs.length })["top" + k] = { file: gs.filter((r) => r["top" + k].file).length, fact: gs.filter((r) => r["top" + k].fact).length };
    }
  }
  out.missed_fact_top4 = rows.filter((r) => !r.top4.fact).map((r) => r.id);
  out.missed_file_top4 = rows.filter((r) => !r.top4.file).map((r) => r.id);
  return out;
}

// ---------------------------------------------------------------- catalog source helpers
function mmprojSha(src, id) {
  const e = CATALOG.lenient(src).mmproj.find((m) => m.model_id === id);
  return e && /^[0-9a-f]{64}$/.test(e.sha256) ? e.sha256 : null;
}

// ---------------------------------------------------------------- the run
async function run(opts) {
  const out = opts.out || "ci-out";
  fs.mkdirSync(out, { recursive: true });
  const parts = resolveParts(opts.parts);
  const ownHome = !opts.home;
  const home = opts.home || fs.mkdtempSync(path.join(os.tmpdir(), "buriti-vd-home-"));
  const work = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-vd-work-"));
  const R = { schema: SCHEMA, platform: process.platform, arch: process.arch, node: process.version, own_home: ownHome, binary: null, startup_ms: null, parts: {}, steps: [], notes: [], timings_noisy: {} };
  const secrets = [];
  let redact = smoke.makeRedactor(secrets);
  const step = async (name, fn) => {
    const t = Date.now();
    try { const d = await fn(); R.steps.push({ name, ok: true, ms: Date.now() - t, detail: d === undefined ? undefined : redact(typeof d === "string" ? d : JSON.stringify(d)).slice(0, 400) }); return true; }
    catch (e) { R.steps.push({ name, ok: false, ms: Date.now() - t, detail: redact(e && e.message ? e.message : e).slice(0, 500) }); return false; }
  };
  const skip = (name, why) => R.steps.push({ name, ok: null, detail: "skipped: " + why });
  const need = (c, msg) => { if (!c) throw new Error(msg); };
  let app = null;
  try {
    if (!exists(opts.exe)) { R.steps.push({ name: "the program executable exists", ok: false, detail: path.basename(opts.exe) + " not found: the build did not produce it" }); return finish(R, out, home, work, ownHome, null, redact, secrets, opts); }
    const st = fs.statSync(opts.exe);
    R.binary = { file: path.basename(opts.exe), mib: Math.round((st.size / 1048576) * 100) / 100 };
    app = await smoke.launch({ exe: opts.exe, env: { BURITI_HOME: home, BURITI_PORT: String(opts.port || (await freePort())), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), ...(opts.diagImage ? { BURITI_DIAG: "1" } : {}) }, timeoutMs: 60000 });
    R.startup_ms = app.startup_ms;
    if (!app.ok) { R.steps.push({ name: "the program starts and prints its address", ok: false, detail: redact(app.log().slice(0, 300)).replace(/\s+/g, " ") }); return finish(R, out, home, work, ownHome, app, redact, secrets, opts); }
    secrets.push(app.token, home, work);
    redact = smoke.makeRedactor(secrets);
    const base = `http://127.0.0.1:${app.port}`;
    const call = (method, p, body, o = {}) => {
      const headers = o.auth === false ? {} : { "X-Buriti-Token": app.token };
      if (o.key) headers.Authorization = "Bearer " + o.key;
      if (body !== undefined) headers["content-type"] = "application/json";
      return fetch(base + p, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(o.timeoutMs || 60000) });
    };
    const json = async (method, p, body, o) => { const r = await call(method, p, body, o); const t = await r.text(); let j = null; try { j = JSON.parse(t); } catch (_) {} return { status: r.status, j, text: t }; };
    // read a Server-Sent-Events chat stream to its end: the text and whether it finished
    const stream = async (p, body, o = {}) => {
      const r = await call("POST", p, body, { ...o, timeoutMs: o.timeoutMs || 300000 });
      if (r.status !== 200) throw new Error(p + " answered " + r.status + " " + redact((await r.text()).slice(0, 160)));
      const rd = r.body.getReader(); const dec = new TextDecoder(); let buf = "", text = "", done = false;
      for (;;) {
        const x = await rd.read(); if (x.done) break;
        buf += dec.decode(x.value, { stream: true }); let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
          if (!line.startsWith("data:")) continue;
          const d = line.slice(5).trim(); if (d === "[DONE]") { done = true; continue; }
          try { const j = JSON.parse(d); const c = j.choices && j.choices[0] && ((j.choices[0].delta && j.choices[0].delta.content) || (j.choices[0].message && j.choices[0].message.content) || j.choices[0].text); if (c) text += c; } catch (_) {}
        }
      }
      return { text, done };
    };
    let settings = null;
    await step("GET /api/settings answers", async () => { const r = await json("GET", "/api/settings"); need(r.status === 200 && r.j, "status " + r.status); settings = r.j; });
    let catalog = [];
    await step("GET /api/catalog answers", async () => { const r = await json("GET", "/api/catalog"); need(r.status === 200 && r.j && Array.isArray(r.j.entries), "status " + r.status); catalog = r.j.entries; });
    const key = () => { try { return fs.readFileSync(path.join(home, "api-key.txt"), "utf8").trim(); } catch (_) { return ""; } };
    { const k0 = key(); if (k0) { secrets.push(k0); redact = smoke.makeRedactor(secrets); } } // the API key never reaches the report

    // the program downloads one catalog entry (model, and the image encoder for a vision model) and checks the SHA-256 itself
    const fetchModel = async (id, label) => {
      const e = catalog.find((x) => x.id === id);
      need(e, `catalog entry ${id} not found`);
      const t0 = Date.now();
      if (opts.allowInstalled && e.installed) R.notes.push(`LOCAL RUN: ${id} was already installed (--allow-installed), the program's download route was NOT exercised for it.`);
      else {
        const r = await json("POST", "/api/catalog/download", { id });
        need(r.status === 200, "download start: status " + r.status + " " + r.text.slice(0, 120));
        const limit = (opts.downloadTimeoutMin || 25) * 60000; let last = null;
        while (Date.now() - t0 < limit) {
          const d = await json("GET", "/api/downloads");
          last = d.j && Array.isArray(d.j) ? d.j.find((x) => x.id === id) : null;
          if (last && last.state === "done") break;
          if (last && last.state === "error") throw new Error("the download failed: " + String(last.message || "").slice(0, 200));
          await sleep(opts.pollMs || 2000);
        }
        need(last && last.state === "done", `the download of ${id} did not finish in ${opts.downloadTimeoutMin || 25} min`);
      }
      const f = path.join(home, "models", e.file);
      need(exists(f), "model file missing from the models folder");
      const size = fs.statSync(f).size;
      need(size === e.size, `size ${size} differs from the catalog ${e.size}`);
      const h = crypto.createHash("sha256");
      await new Promise((res, rej) => fs.createReadStream(f).on("data", (c) => h.update(c)).on("end", res).on("error", rej));
      const sha = h.digest("hex"), want = opts.catalogSrc ? smoke.catalogSha(opts.catalogSrc, id) : null;
      if (want) need(sha === want, "SHA-256 differs from src/catalog/data.json");
      let mm = null;
      if (label === "vision") {
        const mf = path.join(home, "models", e.file.replace(/\.gguf$/i, "") + ".mmproj.gguf");
        need(exists(mf), "image encoder (mmproj) missing next to the model");
        const h2 = crypto.createHash("sha256");
        await new Promise((res, rej) => fs.createReadStream(mf).on("data", (c) => h2.update(c)).on("end", res).on("error", rej));
        const s2 = h2.digest("hex"), w2 = opts.catalogSrc ? mmprojSha(opts.catalogSrc, id) : null;
        if (w2) need(s2 === w2, "mmproj SHA-256 differs from src/catalog/data.json");
        mm = { bytes: fs.statSync(mf).size, sha256_matches_catalog_source: !!w2 };
      }
      R.timings_noisy["download_" + id + "_seconds"] = Math.round((Date.now() - t0) / 100) / 10;
      return { file: e.file, size, sha256_matches_catalog_source: !!want, mmproj: mm };
    };
    const engineReady = async (file) => {
      const r = await json("PUT", "/api/settings", { ...(settings || {}), engine_kind: "native", model: file, model_path: "", ctx_size: 4096 });
      need(r.status === 200 && r.j && r.j.settings && r.j.settings.model === file, "settings not accepted: " + r.status + " " + r.text.slice(0, 120));
      settings = r.j.settings;
      await json("POST", "/api/engine/start");
      const t0 = Date.now(); let state = "", msg = "";
      while (Date.now() - t0 < 300000) { const s = await json("GET", "/api/engine/status"); state = s.j ? s.j.state : ""; msg = s.j && s.j.message ? String(s.j.message) : ""; if (state === "ready" || state === "error") break; await sleep(1000); }
      need(state === "ready", "engine state " + state + (msg ? ": " + msg.slice(0, 160) : ""));
      return Math.round((Date.now() - t0) / 100) / 10;
    };
    const engineStop = async () => { await json("POST", "/api/engine/stop"); for (let i = 0; i < 30; i++) { const s = await json("GET", "/api/engine/status"); if (s.j && s.j.state === "stopped") return; await sleep(500); } };

    // ============================================================ 1. vision
    if (parts.has("vision")) {
      const V = (R.parts.vision = { model: "smolvlm-500m", routes: {} });
      let vm = null;
      const got = await step("vision: the program downloads SmolVLM 500M and its image encoder (SHA-256 checked)", async () => { vm = await fetchModel("smolvlm-500m", "vision"); V.files = vm; return vm; });
      let ready = false;
      if (!got) skip("vision: engine and image questions", "the model was not downloaded");
      else {
        ready = await step("vision: the own engine loads SmolVLM", async () => { const s = await engineReady(vm.file); R.timings_noisy.vision_engine_ready_seconds = s; return `ready in ${s} s (noisy)`; });
        if (!ready) skip("vision: image questions", "the engine did not start");
      }
      if (ready) {
        let caps = null;
        await step("GET /api/vision describes the tiles the engine takes", async () => { const r = await json("GET", "/api/vision"); need(r.status === 200 && r.j && r.j.tile > 0, "answer " + r.text.slice(0, 100)); caps = r.j; V.caps = { tile: caps.tile, per_tile: caps.per_tile, max_grid: caps.max_grid }; return V.caps; });
        const red = makeImage(512, [220, 20, 20]), green = makeImage(512, [20, 170, 40]);
        const redPng = encodePng(red), greenPng = encodePng(green);
        V.images = { red_square_png_bytes: redPng.length, red_png_sha256: crypto.createHash("sha256").update(redPng).digest("hex"), control_green_png_bytes: greenPng.length, size_px: 512, note: "made by this script with node's zlib: a red (or green) square on white, 512x512" };
        const q = "What colour is the big square in this picture? Answer with one word.";
        const ask1 = async (png) => {
          const url = "data:image/png;base64," + png.toString("base64");
          const r = await json("POST", "/v1/chat/completions", { messages: [{ role: "user", content: [{ type: "text", text: q }, { type: "image_url", image_url: { url } }] }], max_tokens: 24, temperature: 0, stream: false }, { auth: false, key: key(), timeoutMs: 300000 });
          need(r.status === 200 && r.j && r.j.choices && r.j.choices[0], "status " + r.status + " " + redact(r.text).slice(0, 200));
          return String((r.j.choices[0].message && r.j.choices[0].message.content) || "");
        };
        const ask2 = async (png) => {
          const tile = toTile(decodePng(png), caps.tile);
          const r = await stream("/api/chat", { messages: [{ role: "user", content: q, images: [{ grid: [0, 0], tiles: [tile.toString("base64")] }] }], max_tokens: 24, temperature: 0 });
          return r.text;
        };
        const t0 = Date.now();
        let a1 = "", a2 = "", c1 = "", c2 = "";
        await step("vision, /v1/chat/completions with the PNG as a data URL (decoded by the program's isolated child): the red square is called red", async () => { a1 = await ask1(redPng).catch((e) => { V.routes.v1_png = { error: redact(e.message).slice(0, 240), says_red: false }; throw e; }); V.routes.v1_png = { answer_excerpt: redact(a1.slice(0, 80)), says_red: /\bred\b/i.test(a1) }; need(/\bred\b/i.test(a1), "the answer does not say red: " + JSON.stringify(a1.slice(0, 80))); return JSON.stringify(a1.slice(0, 60)); });
        if (!V.routes.v1_png || !V.routes.v1_png.says_red) await step("vision, /v1/chat/completions with the PNG, SECOND attempt (a cold first call of the isolated decoder child may exceed its 20 s limit: the first attempt above stays a failure, this one tells whether the route works at all)", async () => { const again = await ask1(redPng); V.routes.v1_png_second_attempt = { answer_excerpt: redact(again.slice(0, 80)), says_red: /\bred\b/i.test(again) }; need(/\bred\b/i.test(again), "the answer does not say red: " + JSON.stringify(again.slice(0, 80))); return JSON.stringify(again.slice(0, 60)); });
        await step("vision, POST /api/chat with 512x512 RGB tiles (the page's route; node stands in for the browser decoder): the red square is called red", async () => { a2 = await ask2(redPng).catch((e) => { V.routes.api_chat_tiles = { error: redact(e.message).slice(0, 240), says_red: false }; throw e; }); V.routes.api_chat_tiles = { answer_excerpt: redact(a2.slice(0, 80)), says_red: /\bred\b/i.test(a2) }; need(/\bred\b/i.test(a2), "the answer does not say red: " + JSON.stringify(a2.slice(0, 80))); return JSON.stringify(a2.slice(0, 60)); });
        await step("vision control: a green square must not get the red answer on either route (the answer must depend on the picture)", async () => { c1 = await ask1(greenPng); c2 = await ask2(greenPng); V.control = { v1_png_excerpt: redact(c1.slice(0, 80)), api_chat_excerpt: redact(c2.slice(0, 80)), v1_says_green: /\bgreen\b/i.test(c1), api_says_green: /\bgreen\b/i.test(c2) }; need(!/\bred\b/i.test(c1) && !/\bred\b/i.test(c2), "a green square was called red: " + JSON.stringify([c1.slice(0, 40), c2.slice(0, 40)])); return JSON.stringify([c1.slice(0, 30), c2.slice(0, 30)]); });
        R.timings_noisy.vision_four_answers_seconds = Math.round((Date.now() - t0) / 100) / 10;
        await step("vision: a text-only /api/chat request without an image still answers (the engine is not stuck on the image)", async () => { const r = await stream("/api/chat", { messages: [{ role: "user", content: "Say hello in one short sentence." }], max_tokens: 12, temperature: 0 }); need(r.text.trim().length > 0, "empty answer"); return r.text.slice(0, 40); });
        await engineStop();
      }
    }

    // ============================================================ 2. document search
    const fetchedEmbedder = { file: null };
    if (parts.has("docs")) {
      const D = (R.parts.docs = { corpus: { files: 8, questions: 30, answerable: 25, note: "synthetic, generated by tools/ci-docs-corpus.js (not the corpus of D134/D142)" }, variants: {}, windows_d142: WINDOWS_D142 });
      const emb = await step("docs: the program downloads Qwen3-Embedding 0.6B (SHA-256 checked)", async () => { const r = await fetchModel("qwen3-embedding-0.6b", "embedding"); fetchedEmbedder.file = r.file; D.embedder = r; return r; });
      const dir = path.join(work, "corpus");
      corpus.write(dir);
      const qs = corpus.questions();
      const waitJob = async (id, limitMs) => {
        const t0 = Date.now();
        for (;;) {
          const s = (await json("GET", "/api/search")).j || {};
          if (!s.job || s.job.id !== id || s.job.state !== "running") return s;
          need(Date.now() - t0 < limitMs, "indexing did not finish in " + Math.round(limitMs / 60000) + " min");
          await sleep(1500);
        }
      };
      const variants = [["words_only", { path: dir, words_only: true }]];
      if (emb) variants.push(["qwen3_embedding_0_6b", { path: dir, embedder: fetchedEmbedder.file }]); else skip("docs: index with Qwen3-Embedding", "the model was not downloaded");
      for (const [name, body] of variants) {
        const V = (D.variants[name] = {});
        await step(`docs: index the corpus (${name}) and ask the 25 answerable questions`, async () => {
          // each variant starts from an empty index list: a second index of the same folder would be the same index
          for (const i of ((await json("GET", "/api/search")).j || {}).indexes || []) await json("DELETE", "/api/search/" + i.id);
          const t0 = Date.now();
          const mk = await json("POST", "/api/search/index", body);
          need(mk.status === 200 && mk.j && mk.j.id, "index: status " + mk.status + " " + mk.text.slice(0, 200));
          const s = await waitJob(mk.j.id, 40 * 60000);
          need(s.job && s.job.state === "done", "indexing ended as " + (s.job && s.job.state) + ": " + (s.job && s.job.error));
          const meta = (s.indexes || []).find((x) => x.id === mk.j.id) || {};
          V.index_seconds_noisy = Math.round((Date.now() - t0) / 100) / 10;
          V.index = { files: meta.files, passages: meta.passages, without_vector: meta.without_vector, model: meta.model || null, failed: meta.failed };
          need(meta.files === 8 && meta.passages > 8, "unexpected index: " + JSON.stringify(V.index));
          if (name !== "words_only") need(meta.model === fetchedEmbedder.file && meta.without_vector === 0, "the index is not made by the embedding model: " + JSON.stringify(V.index));
          const rows = []; const errors = []; const hows = new Set(); const notes = new Set();
          for (const q of qs.filter((x) => x.type !== "unanswerable")) {
            const r = await json("POST", "/api/search/" + mk.j.id + "/query", { question: q.question, used_tokens: 20, passages: 4 }, { timeoutMs: 300000 });
            if (r.status !== 200 || !r.j) { errors.push(q.id + ": " + r.status + " " + r.text.slice(0, 80)); continue; }
            hows.add(r.j.how); notes.add(r.j.note);
            const blocks = parseBlocks(r.j.context || "");
            const row = { id: q.id, type: q.type };
            for (const k of KS) row["top" + k] = scoreAt(q, blocks, k);
            rows.push(row);
          }
          need(!errors.length, errors.length + " question(s) failed: " + errors.slice(0, 3).join(" | "));
          V.how = [...hows].join(","); V.notes = [...notes].map(String).join(",");
          V.hits = tally(rows);
          // the unanswerable ones: only that the app answers (there is nothing to find)
          let un = 0; for (const q of qs.filter((x) => x.type === "unanswerable")) { const r = await json("POST", "/api/search/" + mk.j.id + "/query", { question: q.question, used_tokens: 20, passages: 4 }, { timeoutMs: 300000 }); if (r.status === 200) un++; }
          V.unanswerable_answered_by_the_search = un + "/5 (not scored: the search always returns its best passages)";
          if (name === "words_only") need(V.how === "words", "the words-only index said " + V.how);
          else need(V.how === "meaning", "the embedding index did not search by meaning: " + V.how + " note " + V.notes);
          return `top-4 right file ${V.hits.top4.file}/25, fact ${V.hits.top4.fact}/25 (${V.how})`;
        });
      }
      // a sanity floor, not a claim: the order of the Windows numbers (25/25 and 24/25 at top-4 on an easier corpus), with room for this corpus
      const q3 = D.variants.qwen3_embedding_0_6b, w = D.variants.words_only;
      if (q3 && q3.hits) await step("docs: sanity floor, Qwen3-Embedding finds the right file in at least 20 of 25 questions at top-4 (D142 on Windows: 25 of 25, another corpus)", async () => { need(q3.hits.top4.file >= 20, "only " + q3.hits.top4.file + " of 25"); return q3.hits.top4.file + " of 25"; });
      if (w && w.hits) await step("docs: sanity floor, words only finds the right file in at least 12 of 25 questions at top-4 (D142 on Windows: 24 of 25, another corpus; the corpus here has 10 reworded and 5 Portuguese questions, which words cannot match)", async () => { need(w.hits.top4.file >= 12, "only " + w.hits.top4.file + " of 25"); return w.hits.top4.file + " of 25"; });
      for (const i of ((await json("GET", "/api/search")).j || {}).indexes || []) await json("DELETE", "/api/search/" + i.id);
    }

    // ============================================================ 3. the documents watcher on the real file system
    if (parts.has("watcher")) {
      const W = (R.parts.watcher = { states: [] });
      const wd = path.join(work, "watched");
      fs.mkdirSync(wd, { recursive: true });
      const para = (marker, extra) => `Notes about the ${extra}. The access code for the storeroom is ${marker}, and it is changed once a year. ` + "The room is cleaned on Fridays and the key is kept at the desk. ".repeat(6) + "\n";
      const put = (name, text) => fs.writeFileSync(path.join(wd, name), text);
      put("a.txt", para("ALPHA-111", "first room")); put("b.txt", para("BRAVO-222", "second room")); put("c.txt", para("CHARLIE-333", "third room"));
      let id = null;
      const ask = async (text) => { const r = await json("POST", "/api/search/" + id + "/query", { question: text, used_tokens: 20, passages: 6 }); need(r.status === 200 && r.j, "query: status " + r.status); return r.j; };
      const state = async () => (await json("GET", "/api/search")).j || {};
      const jobDone = () => waitIndexJob(state, () => id, sleep);
      await step("watcher: index a folder of 3 files by words, then switch the watch on", async () => {
        const mk = await json("POST", "/api/search/index", { path: wd, words_only: true });
        need(mk.status === 200 && mk.j && mk.j.id, "index: status " + mk.status + " " + mk.text.slice(0, 160));
        id = mk.j.id;
        const s = await jobDone();
        const meta = (s.indexes || []).find((x) => x.id === id) || {};
        need(meta.files === 3, "files " + meta.files);
        const w = await json("POST", "/api/search/" + id + "/watch", { on: true });
        need(w.status === 200, "watch: status " + w.status + " " + w.text.slice(0, 120));
        const s2 = await state();
        need(s2.watch && s2.watch.items && s2.watch.items[id], "no watch item for the index");
        W.interval_seconds = s2.watch.interval; W.initial_state = s2.watch.items[id].state;
        return `3 files, watch on, interval ${W.interval_seconds} s, state ${W.initial_state}`;
      });
      await step("watcher: the battery rule on a runner without a battery (the scan must not wait for one)", async () => {
        const s = await state();
        W.battery_seen_by_the_program = s.watch ? s.watch.battery : "no watch block";
        let ps = null; try { ps = fs.readdirSync("/sys/class/power_supply"); } catch (_) {}
        W.sys_power_supply = ps === null ? "not readable (not Linux, or no such folder)" : ps;
        need(W.battery_seen_by_the_program !== true, "the program says the runner is on battery");
        need(!s.watch || !Object.values(s.watch.items || {}).some((x) => x.state === "wait_battery"), "a scan is waiting for the battery");
        return `battery = ${JSON.stringify(W.battery_seen_by_the_program)}; /sys/class/power_supply: ${JSON.stringify(W.sys_power_supply)}`;
      });
      await step("watcher: pause and resume are shown by the program", async () => {
        await json("POST", "/api/search/pause", { paused: true });
        const a = await state(); need(a.watch && a.watch.paused === true, "paused was not set");
        await json("POST", "/api/search/pause", { paused: false });
        const b = await state(); need(b.watch && b.watch.paused === false, "resume did not work");
      });
      await sleep(1200); // modification times have a granularity; make sure the changes below are visible by date as well as by size
      await step("watcher: a file added, one changed and one removed on the real disk are seen by the walk (stale 1 changed, 1 added, 1 removed)", async () => {
        put("d.txt", para("DELTA-444", "fourth room")); put("b.txt", para("BRAVO-999", "second room, renovated")); fs.rmSync(path.join(wd, "c.txt"));
        const r = await ask("access code storeroom");
        need(r.stale && r.stale.changed === 1 && r.stale.added === 1 && r.stale.removed === 1, "stale = " + JSON.stringify(r.stale));
        W.stale_after_changes = r.stale;
        return JSON.stringify(r.stale);
      });
      await step("watcher: the update picks the changes up (new text found, removed and old text gone, 3 files, nothing stale)", async () => {
        const u = await json("POST", "/api/search/" + id + "/update", { verify: false });
        need(u.status === 200, "update: status " + u.status + " " + u.text.slice(0, 160));
        const s = await jobDone();
        need(s.job && s.job.state === "done", "job " + (s.job && s.job.state) + ": " + (s.job && s.job.error));
        const meta = (s.indexes || []).find((x) => x.id === id) || {};
        need(meta.files === 3, "files after the update: " + meta.files);
        const all = (await ask("access code storeroom")).context || "";
        need(all.includes("DELTA-444") && all.includes("BRAVO-999"), "the new text was not found");
        need(!all.includes("CHARLIE-333") && !all.includes("BRAVO-222"), "removed or old text is still in the index");
        const again = await ask("access code storeroom");
        need(again.stale === null, "still stale: " + JSON.stringify(again.stale));
        return "DELTA-444 and BRAVO-999 found; CHARLIE-333 and BRAVO-222 gone";
      });
      // the real loop: the program looks by itself every `interval` seconds, one index per 30 s tick
      const cap = (opts.watchWaitMin || 25) * 60;
      if (!(W.interval_seconds > 0) || W.interval_seconds + 150 > cap) skip("watcher: the background loop notices a change by itself", `the interval of this machine (${W.interval_seconds} s) plus a tick does not fit in the wait cap (${cap} s); the manual update above used the same walk and build`);
      else {
        await sleep(1200);
        put("a.txt", para("ALPHA-777", "first room, changed")); put("e.txt", para("ECHO-555", "fifth room"));
        const t0 = Date.now();
        await step(`watcher: the background loop notices a change by itself (waits up to ${W.interval_seconds + 150} s: the interval of this machine plus 150 s)`, async () => {
          let last = null;
          while (Date.now() - t0 < (W.interval_seconds + 150) * 1000) {
            const s = await state(); last = s.watch && s.watch.items ? s.watch.items[id] : null;
            if (last) { if (!W.states.length || W.states[W.states.length - 1] !== last.state) W.states.push(last.state); }
            if (last && last.state === "updated") break;
            await sleep(15000);
          }
          W.loop_seconds_noisy = Math.round((Date.now() - t0) / 1000);
          need(last && last.state === "updated", "the loop did not update the index; last status " + JSON.stringify(last));
          W.loop_status = { state: last.state, updated_files: last.updated_files, pending: last.pending, error: last.error || null };
          const ctx = (await ask("access code storeroom")).context || "";
          need(ctx.includes("ALPHA-777") && ctx.includes("ECHO-555") && !ctx.includes("ALPHA-111"), "the index does not hold the new text after the loop");
          return `updated after ${W.loop_seconds_noisy} s, ${last.updated_files} file(s) re-read; ALPHA-777 and ECHO-555 found, ALPHA-111 gone`;
        });
      }
      await json("DELETE", "/api/search/" + id);
    }
  } catch (e) {
    R.steps.push({ name: "unexpected error", ok: false, detail: redact(String((e && e.stack) || e)).slice(0, 500) });
  }
  return finish(R, out, home, work, ownHome, app, redact, secrets, opts);
}
const freePort = () => new Promise((res, rej) => { const s = require("net").createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); s.on("error", rej); });

async function finish(R, out, home, work, ownHome, app, redact, secrets, opts) {
  if (app) {
    const log = app.log();
    // D177: with --diag-image the program prints how long the PNG child and the image tower took (the "prompt" line of the engine does not include the tower)
    if (opts.diagImage) R.diag_image = log.split(/\r?\n/).filter((l) => /diag image child|diag media tower/.test(l)).slice(0, 12).map((l) => redact(l).slice(0, 220));
    R.engine_log = log.split(/\r?\n/).filter((l) => /\[native\]|neon|avx2|self-?test|panic|panicked/i.test(l)).slice(0, 12).map((l) => redact(l).slice(0, 220));
    const ex = await app.stop();
    R.steps.push({ name: "the program ends when asked (no crash)", ok: !/panic/i.test(log), detail: redact(JSON.stringify(ex)) });
  }
  if (ownHome) { try { fs.rmSync(home, { recursive: true, force: true }); } catch (_) {} }
  try { fs.rmSync(work, { recursive: true, force: true }); } catch (_) {}
  R.summary = { passed: R.steps.filter((s) => s.ok === true).length, failed: R.steps.filter((s) => s.ok === false).length, skipped: R.steps.filter((s) => s.ok === null).length };
  R.notes.push("One run on a shared GitHub-hosted runner: timings are noisy, hit rates come from one synthetic corpus of 8 files and 30 questions (a one-question difference is 4 points), and nothing here is a speed claim. The session token, the API key and the temporary folders are redacted.");
  const body = smoke.makeRedactor([...secrets, app && app.token], false)(JSON.stringify(R, null, 1));
  fs.writeFileSync(path.join(out, "vision-docs.json"), body + "\n");
  return R;
}

// ---------------------------------------------------------------- report section `vision_docs`
function section(dir) {
  let j = null;
  try { j = JSON.parse(fs.readFileSync(path.join(dir, "vision-docs.json"), "utf8")); } catch (_) {}
  if (!j) return { vision_docs: { status: "not run" } };
  return { vision_docs: { status: "measured", note: "The program's own routes on a runner: SmolVLM 500M answering about a generated image (two routes and a control), document search hit rates on a synthetic corpus (words only and Qwen3-Embedding 0.6B) next to the Windows numbers of D142 (another corpus), and the documents watcher on the real file system. One run, noisy timings, NOT a speed claim.", ...j, steps: (j.steps || []).slice(0, 80).map((s) => ({ name: s.name, result: s.ok === true ? "pass" : s.ok === false ? "FAIL" : "skipped", ms: s.ms, detail: s.detail })) } };
}
function render(L, r) {
  const x = r.vision_docs;
  if (!x || x.status === "not run") return;
  L.push("## Vision, document search and documents watcher (validate-vision-docs, D163)");
  L.push(`- platform ${x.platform}/${x.arch}; ${x.summary ? x.summary.passed + " passed, " + x.summary.failed + " failed, " + x.summary.skipped + " skipped" : "no summary"}`);
  const v = x.parts && x.parts.vision;
  if (v) {
    L.push(`- vision (SmolVLM 500M, own engine): caps ${JSON.stringify(v.caps || null)}; image ${v.images ? v.images.size_px + " px, red PNG " + v.images.red_square_png_bytes + " bytes" : "?"}`);
    for (const [k, t] of Object.entries(v.routes || {})) L.push(`  - ${k}: says red ${t.says_red}, ${t.error ? "ERROR " + t.error : "answer " + JSON.stringify(t.answer_excerpt)}`);
    if (Array.isArray(x.diag_image) && x.diag_image.length) { L.push("- diagnostic (diag_image): where the time of an image goes (one run, noisy)"); for (const l of x.diag_image) L.push("  - " + l); }
    if (v.control) L.push(`  - control (green square): /v1 ${JSON.stringify(v.control.v1_png_excerpt)}, /api/chat ${JSON.stringify(v.control.api_chat_excerpt)}`);
  }
  const d = x.parts && x.parts.docs;
  if (d) {
    L.push(`- document search, ${d.corpus.files} files, ${d.corpus.answerable} answerable questions (${d.corpus.note})`);
    L.push("");
    L.push("| variant | index (files / passages) | top-1 file / fact | top-2 file / fact | top-4 file / fact | missed fact at top-4 |");
    L.push("|---|---|---|---|---|---|");
    for (const [n, vv] of Object.entries(d.variants)) if (vv.hits) L.push(`| ${n} (${vv.how}) | ${vv.index.files} / ${vv.index.passages} | ${vv.hits.top1.file} / ${vv.hits.top1.fact} | ${vv.hits.top2.file} / ${vv.hits.top2.fact} | ${vv.hits.top4.file} / ${vv.hits.top4.fact} | ${vv.hits.missed_fact_top4.join(" ") || "-"} |`);
    for (const [n, vv] of Object.entries(d.variants)) if (vv.hits) L.push(`- ${n} by group at top-4 (file / fact): ` + Object.entries(vv.hits.by_group).map(([g, t]) => `${g} ${t.top4.file}/${t.top4.fact} of ${t.n}`).join("; "));
    const w = d.windows_d142;
    L.push(`- Windows (${w.source}): Qwen3-Embedding top-1 ${w.qwen3_embedding_0_6b.top1.join(" / ")}, top-2 ${w.qwen3_embedding_0_6b.top2.join(" / ")}, top-4 ${w.qwen3_embedding_0_6b.top4.join(" / ")}; words only top-1 ${w.words_only.top1.join(" / ")}, top-2 ${w.words_only.top2.join(" / ")}, top-4 ${w.words_only.top4.join(" / ")} (of ${w.answerable})`);
    L.push("");
  }
  const w = x.parts && x.parts.watcher;
  if (w) {
    L.push(`- documents watcher (real file system): interval ${w.interval_seconds} s, initial state ${w.initial_state}, battery seen by the program ${JSON.stringify(w.battery_seen_by_the_program)}, /sys/class/power_supply ${JSON.stringify(w.sys_power_supply)}`);
    L.push(`  - stale after add + change + remove: ${JSON.stringify(w.stale_after_changes || null)}; background loop: ${w.loop_status ? JSON.stringify(w.loop_status) + " after " + w.loop_seconds_noisy + " s, states " + JSON.stringify(w.states) : "not run (see the steps)"}`);
  }
  for (const s of x.steps || []) L.push("  - " + s.result + ": " + s.name + (s.detail ? " -- " + s.detail : ""));
  for (const n of x.notes || []) L.push("- note: " + n);
  L.push("");
}


// Waits until the index `id` is LISTED and its job is not running. The old test ("no job, or the job of another id, or not
// running") returned at once when the state still showed the previous job: a words-only index of three files finishes in
// milliseconds, the new index was not in the list yet and the next step read `files: undefined` (Linux ARM64, 2026-12-07).
async function waitIndexJob(state, getId, sleepFn, tries = 240) {
  let last = null;
  for (let i = 0; i < tries; i++) {
    const s = await state(); last = s;
    const id = getId();
    const listed = (s.indexes || []).some((x) => x.id === id);
    const running = !!(s.job && s.job.id === id && s.job.state === "running");
    if (listed && !running) return s;
    await sleepFn(500);
  }
  throw new Error("the index did not appear or its job did not finish (job " + JSON.stringify(last && last.job) + ", " + ((last && last.indexes) || []).length + " index(es) listed)");
}

module.exports = { ALL_PARTS, resolveParts, waitIndexJob, run, finish, makeImage, encodePng, decodePng, toTile, crc32, parseBlocks, scoreAt, tally, mmprojSha, section, render, WINDOWS_D142, SCHEMA };

if (require.main === module) {
  const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
  const srcPath = arg("catalog-src", CATALOG.DATA);
  run({ exe: arg("bin", process.env.BURITI_BIN || path.join("target", "debug", process.platform === "win32" ? "buriti.exe" : "buriti")), out: arg("out", process.env.BURITI_CI_OUT || "ci-out"), parts: arg("parts", "vision,docs,watcher"), catalogSrc: exists(srcPath) ? fs.readFileSync(srcPath, "utf8") : null, downloadTimeoutMin: +arg("download-timeout-min", "25"), watchWaitMin: +arg("watch-wait-min", "25"), home: arg("home", ""), allowInstalled: process.argv.includes("--allow-installed"), diagImage: process.argv.includes("--diag-image") })
    .then((R) => {
      console.log(JSON.stringify({ binary: R.binary, startup_ms: R.startup_ms, summary: R.summary }));
      for (const s of R.steps) console.log((s.ok === true ? "PASS " : s.ok === false ? "FAIL " : "SKIP ") + s.name + (s.detail ? "  " + s.detail : ""));
      process.exit(R.summary.failed ? 1 : 0);
    })
    .catch((e) => { console.error("ci-visiondocs failed: " + e.message); process.exit(1); });
}
