// The CI side of the quantizer comparison (.github/workflows/compare-quantize.yml, ROADMAP item 85): the files Buriti's own quantizer
// writes against the files `llama-quantize` of the pinned llama.cpp package writes, on the same source model and the same importance
// matrix, TENSOR BY TENSOR, on Linux x86-64, Linux ARM64 and macOS Apple Silicon. On Windows every type was byte-identical (310 of 310
// tensors, Qwen3 0.6B); equality on the other systems was never checked, and the IQ1 formats sort with the C library's `qsort`, whose
// order of equal values differs between systems (BURITI_IQ1_QSORT=msvc|stable). Node only, no packages.
//
//   node tools/ci-quantize.js matrix  [--x86 true] [--arm true] [--mac true]     the runners, for $GITHUB_OUTPUT
//   node tools/ci-quantize.js plan    --types "<list>"                             checks the list (an unknown type is refused), prints it
//   node tools/ci-quantize.js run     --bin <buriti> --dir <work> --types "<list>" [--chunks 6]
//          the pinned llama.cpp package (SHA-256 and size checked, tools/ci-llama.js), the source model (SHA-256 checked,
//          tools/ci-compare-models.json), the importance matrix made by Buriti, then for every type: llama-quantize, Buriti, the comparison
//   node tools/ci-quantize.js answer  --bin <buriti> --dir <work>                  the IQ3_M and IQ2_M files Buriti wrote: do they load and answer?
//   node tools/ci-quantize.js summary --dir <work>                                 the report block and the notices; exit 1 when a default output differs
//   node tools/ci-quantize.js compare <a.gguf> <b.gguf>                            two files by hand (no network, nothing started)
//
// The ONLY third-party program started here is `llama-quantize` of the package of tools/llama-cpp-ci-manifest.txt. It opens no port: it
// reads the source file and the matrix and writes one file. `llama-server`, `llama-bench`, `llama-connect` and every other binary of the
// package are never started by this file (`checkQuantizeBinary`).
"use strict";
const fs = require("fs"), os = require("os"), path = require("path");
const { spawn } = require("child_process");
const { expandList } = require("./ci-list.js");

// planted bugs for the node tests (read once): 1 a different byte in the last block is not seen, 2 the tensor type is not compared,
// 3 a tensor missing on one side is not counted, 4 an unknown type of the list is dropped instead of refused, 5 the IQ1 verdict reads the wrong run
const PLANT = Number(process.env.BURITI_PLANT_A75_CIQ || 0);
const plant = (n) => PLANT === n;

// ------------------------------------------------------------------------------------------------ pure parts (tested)

// every file type `buriti quantize` writes (QType::name of src/quantize/mod.rs); llama-quantize uses the same names
const KNOWN_TYPES = ["Q8_0", "Q4_0", "Q5_0", "Q4_1", "Q5_1", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "IQ4_NL", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"];
const DEFAULT_TYPES = ["IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S", "Q4_K_M", "Q2_K"];
const QSORT_TYPES = ["IQ1_S", "IQ1_M"]; // the two types whose encoder sorts with qsort
const ANSWER_TYPES = ["IQ3_M", "IQ2_M"]; // kept after the comparison for the "does it answer" step
const MODEL = { id: "qwen3-0.6b", label: "F16" }; // the entry of tools/ci-compare-models.json (the model of the Windows comparison)

/** The types of a workflow input, in the order given, upper case, without repeats. Empty = the default; `all` = every known type. Unknown = refused. */
function planTypes(raw) {
  const r = expandList(String(raw == null ? "" : raw).toUpperCase().replace(/-/g, "_"), { all: KNOWN_TYPES, def: DEFAULT_TYPES });
  const items = r.items.map((t) => (t === "ALL" ? null : t)).filter(Boolean);
  const bad = items.filter((t) => !KNOWN_TYPES.includes(t));
  if (bad.length && !plant(4)) throw new Error(`unknown quantization type(s): ${bad.join(", ")}; known: ${KNOWN_TYPES.join(", ")}`);
  const good = items.filter((t) => KNOWN_TYPES.includes(t));
  if (!good.length) throw new Error("no quantization type to compare");
  return good;
}

/** Which Buriti runs a type needs on this system: the default always; for the qsort types outside Windows also both forced orders. */
function modesFor(type, platform = process.platform) {
  return QSORT_TYPES.includes(type) && platform !== "win32" ? ["default", "stable", "msvc"] : ["default"];
}

function matrix(o) {
  const all = [
    ["x86", { name: "Linux x86-64 (quantize)", os: "ubuntu-latest" }],
    ["arm", { name: "Linux ARM64 (quantize)", os: "ubuntu-24.04-arm" }],
    ["mac", { name: "macOS Apple Silicon (quantize)", os: "macos-15" }],
  ];
  const include = all.filter(([k]) => o[k]).map(([, v]) => v);
  return { include: include.length ? include : [all[0][1]] };
}

// ggml tensor types: id -> [name, elements per block, bytes per block] (ggml.h / ggml.c of the pinned llama.cpp)
const GGML = {
  0: ["F32", 1, 4], 1: ["F16", 1, 2], 2: ["Q4_0", 32, 18], 3: ["Q4_1", 32, 20], 6: ["Q5_0", 32, 22], 7: ["Q5_1", 32, 24], 8: ["Q8_0", 32, 34], 9: ["Q8_1", 32, 36],
  10: ["Q2_K", 256, 84], 11: ["Q3_K", 256, 110], 12: ["Q4_K", 256, 144], 13: ["Q5_K", 256, 176], 14: ["Q6_K", 256, 210], 15: ["Q8_K", 256, 292],
  16: ["IQ2_XXS", 256, 66], 17: ["IQ2_XS", 256, 74], 18: ["IQ3_XXS", 256, 98], 19: ["IQ1_S", 256, 50], 20: ["IQ4_NL", 32, 18], 21: ["IQ3_S", 256, 110],
  22: ["IQ2_S", 256, 82], 23: ["IQ4_XS", 256, 136], 24: ["I8", 1, 1], 25: ["I16", 1, 2], 26: ["I32", 1, 4], 27: ["I64", 1, 8], 28: ["F64", 1, 8], 29: ["IQ1_M", 256, 56], 30: ["BF16", 1, 2],
  34: ["TQ1_0", 256, 54], 35: ["TQ2_0", 256, 66],
};
const typeName = (t) => (GGML[t] ? GGML[t][0] : "type" + t);

/**
 * The header of a GGUF file from its first bytes: the tensors (name, dims, type, offset from the start of the FILE, bytes) and the
 * metadata values that are numbers or strings. Throws "need more bytes" when `buf` ends inside the header (the caller reads more).
 */
function parseGguf(buf, fileSize) {
  let p = 0;
  const need = (n) => { if (p + n > buf.length) throw new Error("need more bytes"); };
  const u32 = () => { need(4); const v = buf.readUInt32LE(p); p += 4; return v; };
  const u64 = () => { need(8); const v = buf.readBigUInt64LE(p); p += 8; if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("GGUF: a number is too large"); return Number(v); };
  const str = () => { const n = u64(); if (n > 1 << 28) throw new Error("GGUF: a string is too long"); need(n); const s = buf.toString("utf8", p, p + n); p += n; return s; };
  const SIZES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const value = (t, keep) => {
    if (t === 8) return str();
    if (t === 9) { const it = u32(), n = u64(); if (it in SIZES) { need(SIZES[it] * n); p += SIZES[it] * n; } else for (let i = 0; i < n; i++) value(it, false); return undefined; }
    if (!(t in SIZES)) throw new Error("GGUF: unknown metadata type " + t);
    need(SIZES[t]);
    let v;
    if (keep) v = t === 4 ? buf.readUInt32LE(p) : t === 5 ? buf.readInt32LE(p) : t === 10 ? Number(buf.readBigUInt64LE(p)) : t === 0 || t === 7 ? buf[p] : undefined;
    p += SIZES[t];
    return v;
  };
  need(4);
  if (buf.toString("latin1", 0, 4) !== "GGUF") throw new Error("not a GGUF file");
  p = 4;
  const version = u32();
  if (version < 2 || version > 3) throw new Error("GGUF version " + version + " is not read here");
  const nTensors = u64(), nKv = u64();
  if (nTensors > 1 << 20 || nKv > 1 << 20) throw new Error("GGUF: absurd counts");
  const meta = {};
  for (let i = 0; i < nKv; i++) { const k = str(); const v = value(u32(), true); if (v !== undefined && (typeof v !== "string" || v.length <= 200)) meta[k] = v; }
  const tensors = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str(), nd = u32();
    if (nd > 8) throw new Error("GGUF: a tensor with " + nd + " dimensions");
    const dims = [];
    for (let k = 0; k < nd; k++) dims.push(u64());
    const type = u32(), offset = u64();
    tensors.push({ name, dims, type, rel: offset });
  }
  const align = Number.isInteger(meta["general.alignment"]) && meta["general.alignment"] > 0 ? meta["general.alignment"] : 32;
  const dataStart = Math.ceil(p / align) * align;
  const byRel = tensors.slice().sort((a, b) => a.rel - b.rel);
  for (let i = 0; i < byRel.length; i++) {
    const t = byRel[i], g = GGML[t.type], n = t.dims.reduce((a, b) => a * b, 1);
    t.offset = dataStart + t.rel;
    if (g && n % g[1] === 0) { t.bytes = (n / g[1]) * g[2]; t.block = g[2]; }
    else { // a type this table does not know: everything up to the next tensor (padding included), said in the result
      const end = i + 1 < byRel.length ? dataStart + byRel[i + 1].rel : fileSize;
      if (!Number.isFinite(end)) throw new Error("GGUF: the size of tensor " + t.name + " is unknown");
      t.bytes = end - t.offset; t.block = 0; t.size_from_gap = true;
    }
    if (fileSize != null && t.offset + t.bytes > fileSize) throw new Error("GGUF: tensor " + t.name + " runs past the end of the file");
  }
  return { version, align, dataStart, meta, tensors };
}

/** Dimensions without the trailing ones: llama-quantize b13683 writes every tensor with four dimensions ([1024] as [1024,1,1,1]),
  * the own quantizer writes the dimensions the tensor has. The same shape either way (first run of compare-quantize, 2027-01-01). */
function trimDims(d) {
  const v = d.map(Number);
  while (v.length > 1 && v[v.length - 1] === 1) v.pop();
  return v;
}

/**
 * Two files tensor by tensor. `a` is OURS, `b` the reference; each is { header: parseGguf(..), read: (offset, length) => Buffer }.
 * Equal = the same type, the same dimensions and the same bytes. Metadata is not compared (the two programs write different keys).
 */
function compareTensors(a, b, { chunk = 4 << 20, firstN = 8 } = {}) {
  const mapB = new Map(b.header.tensors.map((t) => [t.name, t]));
  const out = { tensors_ours: a.header.tensors.length, tensors_reference: b.header.tensors.length, compared: 0, equal: 0, different: [], missing_in_ours: [], missing_in_reference: [], types: {}, by_type: {}, header_differs: 0 };
  for (const ta of a.header.tensors) {
    const tb = mapB.get(ta.name);
    if (!tb) { if (!plant(3)) out.missing_in_reference.push(ta.name); continue; }
    mapB.delete(ta.name);
    out.compared++;
    const tn = typeName(tb.type);
    out.types[tn] = (out.types[tn] || 0) + 1;
    // per reference tensor type: how many tensors and blocks were compared byte by byte and how many differ (for diffShareLine)
    const bt = (out.by_type[tn] = out.by_type[tn] || { tensors: 0, tensors_different: 0, blocks: 0, blocks_different: 0, header_differs: 0 });
    bt.tensors++;
    let why = null, blocksDiff = 0, firstByte = -1, headerDiffers = false;
    if (ta.type !== tb.type && !plant(2)) why = `type ${typeName(ta.type)} against ${tn}`;
    else if (JSON.stringify(trimDims(ta.dims)) !== JSON.stringify(trimDims(tb.dims))) why = `shape [${ta.dims}] against [${tb.dims}]`;
    else if (ta.bytes !== tb.bytes) why = `${ta.bytes} bytes against ${tb.bytes}`;
    else {
      const blk = ta.block || 1, step = Math.max(blk, Math.floor(chunk / blk) * blk);
      for (let o = 0; o < ta.bytes; o += step) {
        const n = Math.min(step, ta.bytes - o);
        const x = a.read(ta.offset + o, n), y = b.read(tb.offset + o, n);
        if (x.length !== n || y.length !== n) { why = "the file ends inside the tensor"; break; }
        if (x.equals(y)) continue;
        for (let k = 0; k < n; k += blk) {
          const e = Math.min(n, k + blk);
          if (plant(1) && o + e === ta.bytes) continue;
          if (x.compare(y, k, e, k, e) !== 0) { blocksDiff++; if (firstByte < 0) { let q = k; while (x[q] === y[q]) q++; firstByte = o + q; } }
        }
      }
      if (!why && blocksDiff) why = `${blocksDiff} of ${Math.ceil(ta.bytes / blk)} ${ta.block ? "blocks" : "bytes"} differ, the first at byte ${firstByte}`;
    }
    if (why !== null && blocksDiff === 0) headerDiffers = true; // type, shape or size differs (or the file ended): not a difference of block bytes
    if (why !== null) { bt.tensors_different++; if (headerDiffers) { bt.header_differs++; out.header_differs++; } }
    if (!headerDiffers) { bt.blocks += Math.ceil(ta.bytes / (ta.block || 1)); bt.blocks_different += blocksDiff; }
    if (why === null) out.equal++;
    else if (out.different.length < firstN) out.different.push({ name: ta.name, type: tn, why });
    else out.more_different = (out.more_different || 0) + 1;
  }
  if (!plant(3)) out.missing_in_ours = [...mapB.keys()];
  out.identical = out.equal === out.compared && out.compared > 0 && !out.missing_in_ours.length && !out.missing_in_reference.length;
  out.n_different = out.compared - out.equal;
  return out;
}

/** One line for a comparison. */
function cmpLine(c) {
  if (!c) return "no comparison";
  let s = `${c.equal} of ${c.compared} tensors byte-identical`;
  if (c.missing_in_ours.length) s += `; ${c.missing_in_ours.length} tensors only in the reference (${c.missing_in_ours.slice(0, 3).join(", ")})`;
  if (c.missing_in_reference.length) s += `; ${c.missing_in_reference.length} tensors only in ours (${c.missing_in_reference.slice(0, 3).join(", ")})`;
  if (c.different.length) s += "; first differing: " + c.different.slice(0, 4).map((d) => `${d.name} [${d.type}: ${d.why}]`).join("; ") + (c.n_different > 4 ? `; and ${c.n_different - 4} more` : "");
  return s;
}

/**
 * For a comparison with differing tensors: are type, shape and size equal everywhere and only block bytes differ, and which share of the
 * blocks differs, per reference tensor type. Null when nothing differs (or for a result written before these counts existed).
 */
function diffShareLine(c) {
  if (!c || !c.by_type || !(c.n_different > 0)) return null;
  const pct = (a, b) => (b > 0 ? (a / b >= 0.0001 || a === 0 ? ((100 * a) / b).toFixed(2) : "under 0.01") + "%" : "-");
  const kinds = Object.entries(c.by_type).filter(([, v]) => v.tensors_different > 0).sort((x, y) => y[1].blocks_different - x[1].blocks_different);
  const head = c.header_differs ? `${c.header_differs} of the ${c.n_different} differing tensors differ in type, shape or size (not only in block bytes)` : `type, shape and size are equal in all ${c.n_different} differing tensors: only block bytes differ`;
  const shares = kinds.map(([k, v]) => v.blocks === 0 ? `${k} no block compared (${v.header_differs} tensor(s) differ in type, shape or size)` : `${k} ${pct(v.blocks_different, v.blocks)} of its blocks (${v.blocks_different} of ${v.blocks}, in ${v.tensors_different - v.header_differs} of ${v.tensors} tensors${v.header_differs ? "; " + v.header_differs + " more differ in type, shape or size" : ""})`);
  return `${head}; share of differing blocks by reference tensor type: ${shares.join("; ")}`;
}

/** What the two forced orders say about this system's qsort, for one type. `runs`: { default, stable, msvc } -> comparison or null. */
function qsortVerdict(runs) {
  const same = (m) => !!(runs[plant(5) && m === "stable" ? "msvc" : m] && runs[plant(5) && m === "stable" ? "msvc" : m].identical);
  const s = same("stable"), m = same("msvc"), d = same("default");
  if (!runs.stable || !runs.msvc) return { order: "unknown", text: "one of the forced runs is missing: no answer" };
  if (s && m) return { order: "either", text: "both orders give the reference bytes (no tie decided a block on this model)" + (d ? "" : "; BUT the default run differs: read its line") };
  if (s) return { order: "stable", text: "the STABLE order equals this system's llama-quantize, the Microsoft order does not" + (d ? "; the default is right here" : "; the default run differs from the stable run: a defect") };
  if (m) return { order: "msvc", text: "the MICROSOFT order equals this system's llama-quantize, the stable order does not: the default of this system should change" };
  return { order: "neither", text: "NEITHER order equals this system's llama-quantize: this C library sorts ties in a third way (or the difference is elsewhere)" };
}

/** The lines of the report. `R` = results.json of `run`. */
function render(R) {
  const L = [`system ${R.platform}/${R.arch}; llama.cpp ${R.llama_tag || "?"}; source ${R.source || "?"}; matrix ${R.imatrix || "?"} (${R.chunks} chunks); ${R.threads} threads`];
  if (R.error) L.push("RUN ERROR: " + R.error);
  for (const t of R.types || []) {
    if (!t.reference || !t.reference.ok) { L.push(`NOREF ${t.type}: llama-quantize wrote no file: ${(t.reference && t.reference.error) || "not run"}`); continue; }
    for (const mode of Object.keys(t.ours)) {
      const o = t.ours[mode];
      const tag = !o.ok ? "ERROR" : o.cmp.identical ? "SAME " : "DIFF ";
      L.push(`${tag} ${t.type}${mode === "default" ? "" : " [BURITI_IQ1_QSORT=" + mode + "]"}: ${o.ok ? cmpLine(o.cmp) : o.error}${o.ok && o.cmp.types ? " (reference tensor types: " + Object.entries(o.cmp.types).map(([k, v]) => k + " " + v).join(", ") + ")" : ""}`);
      const share = o.ok && !o.cmp.identical ? diffShareLine(o.cmp) : null;
      if (share) L.push(`DIFFWHERE ${t.type}${mode === "default" ? "" : " [BURITI_IQ1_QSORT=" + mode + "]"}: ${share}`);
    }
    if (t.qsort) L.push(`QSORT ${t.type}: ${t.qsort.text}`);
  }
  return L;
}

/** Did every DEFAULT output equal the reference? (The verdict of the job.) */
function allDefaultSame(R) {
  return !R.error && (R.types || []).length > 0 && R.types.every((t) => t.reference && t.reference.ok && t.ours.default && t.ours.default.ok && t.ours.default.cmp.identical);
}

// ------------------------------------------------------------------------------------------------ the parts that touch the machine

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const argv = process.argv.slice(2);
const arg = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
const NOTICE_MAX = 3500; // a notice is cut there (and the reader of the annotations shows no more)
const escNotice = (s) => String(s).replace(/%/g, "%25").replace(/\r?\n/g, "%0A");
function notice(kind, title, text) { console.log(`::${kind} title=quantize ${title}::` + escNotice(text).slice(0, NOTICE_MAX)); }
/**
 * The notices of a list of report lines: whole lines only, as many notices as it takes, none above the limit ("<title>, report N of M").
 * Lines of the same type stay together when they fit (a line that starts with a tag and a type name: "DIFF  IQ1_M ...", "QSORT IQ1_M: ...").
 * A single line above the limit is cut at the limit and says so at its end; nothing else is ever dropped.
 */
function splitNotices(lines, max = NOTICE_MAX - 100) {
  const typeOf = (l) => { const m = /^[A-Z]+\s+([A-Z0-9_]+)\b/.exec(l); return m && KNOWN_TYPES.includes(m[1]) ? m[1] : null; };
  const groups = [];
  for (const l of lines) {
    const ty = typeOf(l), g = groups[groups.length - 1];
    if (ty && g && g.type === ty) g.lines.push(l); else groups.push({ type: ty, lines: [l] });
  }
  const size = (ls) => escNotice(ls.join("\n")).length;
  const fit = (l) => { if (size([l]) <= max) return l; const mark = " [line cut: the full line is in the job log]"; let s = l; while (size([s + mark]) > max) s = s.slice(0, Math.max(0, s.length - 50)); return s + mark; };
  const out = [];
  let cur = [];
  const flush = () => { if (cur.length) { out.push(cur); cur = []; } };
  for (const g of groups) {
    const ls = g.lines.map(fit);
    if (size([...cur, ...ls]) <= max) { cur.push(...ls); continue; }
    flush();
    for (const l of ls) { if (cur.length && size([...cur, l]) > max) flush(); cur.push(l); }
  }
  flush();
  return out.map((ls) => ls.join("\n"));
}
function notices(kind, title, lines) {
  const parts = splitNotices(lines);
  parts.forEach((p, i) => notice(kind, parts.length > 1 ? `${title}, report ${i + 1} of ${parts.length}` : title, p));
}
const log = (m) => console.log(`[ci-quantize ${new Date().toISOString().slice(11, 19)}] ${m}`);

/** Opens a GGUF file: the header (read in growing pieces) and a positional reader. */
function openGguf(file) {
  const fd = fs.openSync(file, "r"), size = fs.fstatSync(fd).size;
  let header = null;
  for (let n = 8 << 20; ; n *= 4) {
    const buf = Buffer.alloc(Math.min(n, size));
    fs.readSync(fd, buf, 0, buf.length, 0);
    try { header = parseGguf(buf, size); break; } catch (e) { if (e.message !== "need more bytes" || buf.length >= size || n > 1 << 30) { fs.closeSync(fd); throw e; } }
  }
  const read = (offset, length) => { const b = Buffer.alloc(length); const got = fs.readSync(fd, b, 0, length, offset); return got === length ? b : b.subarray(0, got); };
  return { header, read, size, close: () => fs.closeSync(fd) };
}
function compareFiles(ours, reference) {
  const a = openGguf(ours), b = openGguf(reference);
  try { return compareTensors(a, b); } finally { a.close(); b.close(); }
}

/** The single gate through which a binary of the package is started by THIS file: `llama-quantize`, inside the verified folder. */
function checkQuantizeBinary(binPath, root) {
  const base = path.basename(binPath).replace(/\.exe$/i, "");
  if (base !== "llama-quantize") throw new Error("refused: this workflow starts only llama-quantize, not " + base);
  const r = path.resolve(root), b = path.resolve(binPath);
  if (!b.startsWith(r + path.sep)) throw new Error("refused: the binary is not inside the verified package folder");
  return b;
}

/** `llama-quantize --imatrix <matrix> <source> <output> <TYPE> <threads>`: no port, no network; a time limit. */
function runLlamaQuantize({ bin, root, source, matrixFile, out, type, threads, timeoutMs = 60 * 60000, spawnFn = spawn }) {
  const exe = checkQuantizeBinary(bin, root);
  if (!KNOWN_TYPES.includes(type)) throw new Error("refused: not a known type: " + type);
  const dir = path.dirname(exe);
  const t0 = Date.now();
  return new Promise((resolve) => {
    const p = spawnFn(exe, ["--imatrix", matrixFile, source, out, type, String(threads)], { cwd: dir, env: { ...process.env, LD_LIBRARY_PATH: dir, DYLD_LIBRARY_PATH: dir }, stdio: ["ignore", "pipe", "pipe"] });
    let tail = "";
    const add = (d) => { tail = (tail + d).slice(-4000); };
    p.stdout.on("data", add); p.stderr.on("data", add);
    const timer = setTimeout(() => { try { p.kill("SIGKILL"); } catch (_) {} }, timeoutMs);
    p.on("error", (e) => { clearTimeout(timer); resolve({ ok: false, error: "could not start: " + e.message }); });
    p.on("close", (code, sig) => {
      clearTimeout(timer);
      const seconds = Math.round((Date.now() - t0) / 100) / 10;
      const ok = code === 0 && fs.existsSync(out) && fs.statSync(out).size > 0;
      resolve(ok ? { ok, seconds, bytes: fs.statSync(out).size } : { ok: false, seconds, error: `exit ${code}${sig ? " signal " + sig : ""}: ${tail.replace(/\s+/g, " ").slice(-300)}` });
    });
  });
}

/** One instance of our program on a data folder that stays (the model and the matrix are in it). `env` adds the qsort switch. */
async function startApp(exe, home, env) {
  const S = require("./app-smoke.js"), L = require("./ci-llama.js");
  const app = await S.launch({ exe, env: { BURITI_HOME: home, BURITI_PORT: String(await L.freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), ...env }, timeoutMs: 90000 });
  if (!app.ok) { const tail = app.log().replace(/\s+/g, " ").slice(0, 300); await app.stop(); throw new Error("the program did not print its address: " + tail); }
  const call = async (method, p, body, timeoutMs = 60000) => {
    const r = await fetch(`http://127.0.0.1:${app.port}/api${p}`, { method, headers: { "X-Buriti-Token": app.token, ...(body === undefined ? {} : { "content-type": "application/json" }) }, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });
    const text = await r.text();
    let j = null;
    try { j = JSON.parse(text); } catch (_) {}
    return { status: r.status, j, text: text.split(app.token).join("<token>") };
  };
  /** Starts a job with POST `route` and waits for it in GET /api/downloads (the same id and sequence number). */
  const job = async (route, body, what, timeoutMs) => {
    const st = await call("POST", route, body);
    if (st.status !== 200 || !st.j || !st.j.id) throw new Error(`${what}: HTTP ${st.status} ${st.text.slice(0, 240)}`);
    const { id, seq, output } = st.j;
    const t0 = Date.now();
    let last = null;
    while (Date.now() - t0 < timeoutMs) {
      await sleep(2000);
      const d = await call("GET", "/downloads");
      const list = Array.isArray(d.j) ? d.j : d.j && Array.isArray(d.j.downloads) ? d.j.downloads : d.j && typeof d.j === "object" ? Object.entries(d.j).map(([k, v]) => ({ id: k, ...v })) : [];
      last = list.find((x) => x && x.id === id && (!x.detail || x.detail.seq === undefined || x.detail.seq === seq)) || null;
      if (last && last.state !== "running") break;
    }
    if (!last || last.state !== "done") throw new Error(`${what}: ${last ? last.state + " " + String(last.message || last.error || "").slice(0, 200) : "no such job in the list"} after ${Math.round((Date.now() - t0) / 1000)} s`);
    return { output, seconds: Math.round((Date.now() - t0) / 100) / 10 };
  };
  return { app, call, job, stop: () => app.stop() };
}

async function run() {
  const L = require("./ci-llama.js"), CR = require("./ci-compare-run.js");
  const exe = path.resolve(arg("bin", path.join("target", "debug", "buriti")));
  const dir = path.resolve(arg("dir"));
  const types = planTypes(arg("types", ""));
  const chunks = Math.max(1, Math.min(40, Number(arg("chunks", "6")) || 6));
  const outDir = path.resolve(arg("out", process.env.BURITI_CI_OUT || "ci-out"));
  const home = path.join(dir, "home"), refDir = path.join(dir, "ref"), keep = path.join(dir, "keep"), resultFile = path.join(dir, "results.json");
  for (const d of [path.join(home, "models"), refDir, keep]) fs.mkdirSync(d, { recursive: true });
  const threads = Math.max(1, Math.min(4, os.cpus().length));
  const R = { schema: "buriti-ci-quantize/1", platform: process.platform, arch: process.arch, threads, chunks, types: [], error: null };
  const save = () => fs.writeFileSync(resultFile, JSON.stringify(R, null, 1) + "\n");
  save();
  try {
    if (!fs.existsSync(exe)) throw new Error("the program was not built: " + path.basename(exe));
    // 1. the pinned llama.cpp package: SHA-256 and size against the manifest, members listed, extracted into a new folder
    const prep = await L.prepareLlama({ manifestPath: path.join(__dirname, "llama-cpp-ci-manifest.txt"), outDir: path.join(dir, "llama"), downloadDir: path.join(dir, "dl"), log });
    R.llama_tag = prep.tag;
    const lq = L.findBinary(prep.root, "llama-quantize");
    if (!lq) throw new Error(`the llama.cpp package ${prep.asset} has no llama-quantize: nothing can be compared on this system`);
    checkQuantizeBinary(lq, prep.root);
    // 2. the source model, as data
    const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
    const f = models[MODEL.id] && models[MODEL.id].files[MODEL.label];
    if (!f || !/^[0-9a-f]{64}$/.test(f.sha256 || "")) throw new Error(`tools/ci-compare-models.json has no ${MODEL.id} ${MODEL.label} file with a SHA-256`);
    const source = await CR.fetchFile(f, path.join(home, "models", f.file), outDir, `${MODEL.id} ${MODEL.label} (quantizer source)`);
    R.source = `${f.file} (${f.bytes} bytes, SHA-256 ${f.sha256.slice(0, 12)})`;
    save();
    // 3. the importance matrix, made by Buriti (its own engine runs the F16 file over the built-in calibration text)
    let A = await startApp(exe, home, {});
    let matrixName;
    try {
      const im = await A.job("/imatrix/start", { model: f.file, chunks }, "importance matrix", 90 * 60000);
      matrixName = im.output;
      R.imatrix = matrixName; R.imatrix_seconds = im.seconds;
      log(`importance matrix ${matrixName} in ${im.seconds} s`);
    } finally { await A.stop(); }
    const matrixFile = path.join(home, "imatrix", matrixName);
    if (!fs.existsSync(matrixFile)) throw new Error("the importance matrix file is not where it is expected: imatrix/" + matrixName);
    save();
    // 4. every type: the reference first, then our runs (one fresh program per qsort mode: the switch is read once per process)
    // ONE program at a time: a data folder takes one running Buriti (instance.lock), so a change of mode stops the one that runs
    let cur = null;
    const appFor = async (mode) => {
      if (cur && cur.mode === mode) return cur.app;
      if (cur) { await cur.app.stop(); cur = null; }
      cur = { mode, app: await startApp(exe, home, mode === "default" ? {} : { BURITI_IQ1_QSORT: mode }) };
      return cur.app;
    };
    try {
      for (const type of types) {
        const T = { type, reference: null, ours: {}, qsort: null };
        R.types.push(T);
        const ref = path.join(refDir, `ref-${type}.gguf`);
        log(`${type}: llama-quantize`);
        T.reference = await runLlamaQuantize({ bin: lq, root: prep.root, source, matrixFile, out: ref, type, threads });
        if (T.reference.ok) {
          for (const mode of modesFor(type)) {
            const o = (T.ours[mode] = { ok: false });
            try {
              log(`${type}: Buriti (${mode})`);
              const a = await appFor(mode);
              const q = await a.job("/quantize/start", { model: f.file, type, allow_requantize: false, overrides: [], imatrix: matrixName }, `quantize ${type}`, 90 * 60000);
              const mine = path.join(home, "models", q.output);
              o.seconds = q.seconds; o.bytes = fs.statSync(mine).size;
              o.cmp = compareFiles(mine, ref);
              o.ok = true;
              if (mode === "default" && ANSWER_TYPES.includes(type)) fs.renameSync(mine, path.join(keep, type + ".gguf"));
              else fs.rmSync(mine, { force: true });
            } catch (e) { o.error = String(e.message || e).slice(0, 400); }
            save();
          }
          if (modesFor(type).length > 1) T.qsort = qsortVerdict({ default: T.ours.default && T.ours.default.cmp, stable: T.ours.stable && T.ours.stable.cmp, msvc: T.ours.msvc && T.ours.msvc.cmp });
        }
        fs.rmSync(ref, { force: true }); // disk guard: one reference at a time
        save();
        log(render({ ...R, types: [T] }).slice(1).join(" | "));
      }
    } finally { if (cur) await cur.app.stop(); }
  } catch (e) {
    R.error = String(e.message || e).slice(0, 600);
    save();
    notice("error", "run", R.error);
    console.error(String(e.stack || e));
    process.exit(1);
  }
  save();
}

async function answer() {
  const MR = require("./models-run.js");
  const exe = path.resolve(arg("bin", path.join("target", "debug", "buriti")));
  const dir = path.resolve(arg("dir")), out = path.join(path.resolve(arg("out", process.env.BURITI_CI_OUT || "ci-out")), "quantize-answers");
  const lines = [];
  let bad = 0;
  for (const type of ANSWER_TYPES) {
    const file = path.join(dir, "keep", type + ".gguf");
    if (!fs.existsSync(file)) { lines.push(`${type}: not made in this run (not in the list of types, or its quantization failed)`); continue; }
    const r = await MR.runModel({ exe, file, label: "buriti-quantized-" + type, kind: "format", out });
    if (r.status !== "ok") bad++;
    lines.push(`${type}: ${r.status === "ok" ? "loads and answers" : "FAILED: " + r.error}; ready in ${r.timings_noisy.engine_ready_seconds || "?"} s`);
    for (const x of r.runs) lines.push(`  ${x.prompt_id}: ${x.ok ? `${x.tokens.length} tokens, finish ${x.finish_reason}, text starts ${JSON.stringify(x.excerpt_40)}` : "FAILED " + x.error}`);
  }
  lines.push("no verdict on quality: the first 40 characters of each answer are shown for a person to read");
  console.log(["=== QUANTIZE-ANSWERS BEGIN ===", ...lines, "=== QUANTIZE-ANSWERS END ==="].join("\n"));
  notice(bad ? "error" : "notice", "answers of the files Buriti quantized", lines.join("\n"));
  if (bad) process.exit(1);
}

function summary() {
  const file = path.join(path.resolve(arg("dir")), "results.json");
  if (!fs.existsSync(file)) { notice("error", "comparison", "no results: the run step did not start"); process.exit(1); }
  const R = JSON.parse(fs.readFileSync(file, "utf8"));
  const lines = render(R), ok = allDefaultSame(R);
  lines.push(ok ? "VERDICT: every default output of Buriti is byte-identical to this system's llama-quantize" : "VERDICT: at least one default output differs, was not made, or has no reference (lines DIFF, ERROR, NOREF)");
  console.log(["=== QUANTIZE-COMPARE BEGIN ===", ...lines, "=== QUANTIZE-COMPARE END ==="].join("\n"));
  // a notice is cut at 3500 characters: the lines go out in as many notices as it takes, none cut (the lines of IQ1_M and the default line
  // of IQ1_S were lost that way in the first reports, 2027-01-02). The verdict goes first, then every line in the order of the report.
  const head = lines.filter((l) => /^(system|RUN ERROR|QSORT|VERDICT|NOREF|ERROR|DIFF)/.test(l)), rest = lines.filter((l) => /^SAME/.test(l));
  notices(ok ? "notice" : "error", "comparison", [head[head.length - 1], ...head.slice(0, -1)]);
  if (rest.length) notices("notice", "identical types", rest.map((l) => l.replace(/ \(reference tensor types:.*$/, "")));
  if (!ok) process.exit(1);
}

if (require.main === module) {
  const part = argv[0];
  (async () => {
    if (part === "matrix") {
      const line = "matrix=" + JSON.stringify(matrix({ x86: arg("x86") === "true", arm: arg("arm") === "true", mac: arg("mac") === "true" }));
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, line + "\n");
      console.log(line);
    } else if (part === "plan") {
      console.log("types: " + planTypes(arg("types", "")).join(","));
    } else if (part === "run" && arg("dir")) await run();
    else if (part === "answer" && arg("dir")) await answer();
    else if (part === "summary" && arg("dir")) summary();
    else if (part === "compare" && argv[1] && argv[2]) {
      const c = compareFiles(argv[1], argv[2]);
      console.log(cmpLine(c));
      process.exit(c.identical ? 0 : 1);
    } else {
      console.error("usage: node tools/ci-quantize.js <matrix|plan|run|answer|summary|compare> ... (see the head of the file)");
      process.exit(2);
    }
  })().catch((e) => { notice("error", String(part), String(e.message || e)); console.error(String(e.stack || e)); process.exit(1); });
}

module.exports = { diffShareLine, splitNotices, NOTICE_MAX, KNOWN_TYPES, DEFAULT_TYPES, QSORT_TYPES, ANSWER_TYPES, MODEL, GGML, planTypes, modesFor, matrix, parseGguf, compareTensors, trimDims, cmpLine, qsortVerdict, render, allDefaultSame, checkQuantizeBinary, runLlamaQuantize, openGguf, compareFiles };
