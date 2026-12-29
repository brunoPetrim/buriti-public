// node --test tools/ci-visiondocs.test.js   (pure functions of tools/ci-visiondocs.js and the corpus; no program is started)
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const zlib = require("zlib");
const V = require("./ci-visiondocs.js");
const C = require("./ci-docs-corpus.js");

test("the corpus self-test passes (every fact in exactly one file, unanswerable questions stay unanswerable)", () => { C.selfTest(); });

test("the PNG writer makes a valid file that reads back to the same pixels", () => {
  const img = V.makeImage(64, [220, 20, 20]);
  const png = V.encodePng(img);
  assert.strictEqual(png.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  const back = V.decodePng(png);
  assert.strictEqual(back.width, 64);
  assert.ok(back.rgb.equals(img.rgb));
  // the picture really is a red square on white
  const px = (x, y) => Array.from(back.rgb.subarray((y * 64 + x) * 3, (y * 64 + x) * 3 + 3));
  assert.deepStrictEqual(px(32, 32), [220, 20, 20]);
  assert.deepStrictEqual(px(2, 2), [255, 255, 255]);
});

test("the CRC matches node's own zlib.crc32 and a damaged chunk is refused", () => {
  const data = Buffer.from("IHDRsomething");
  if (typeof zlib.crc32 === "function") assert.strictEqual(V.crc32(data), zlib.crc32(data));
  assert.strictEqual(V.crc32(Buffer.from("123456789")), 0xcbf43926); // the standard check value
  const png = V.encodePng(V.makeImage(16, [1, 2, 3]));
  png[40] ^= 0xff; // damage the IDAT data
  assert.throws(() => V.decodePng(png), /CRC|inflate|incorrect/i);
});

test("toTile scales to the tile size the engine declares", () => {
  const big = V.decodePng(V.encodePng(V.makeImage(64, [10, 20, 30])));
  const t = V.toTile(big, 32);
  assert.strictEqual(t.length, 32 * 32 * 3);
  assert.deepStrictEqual(Array.from(t.subarray((16 * 32 + 16) * 3, (16 * 32 + 16) * 3 + 3)), [10, 20, 30]);
});

const CTX = [
  "Below are passages ... [file: NAME].\n",
  "[1] file: library-membership.md (part 2 of 3)\n```\nA member may keep at most 8 books at the same time.\n```\n",
  "[2] file: ferry-timetable.txt (part 1 of 2)\n```\nThe crossing takes 35 minutes in calm water.\n```\n",
  "[3] file: kiln-manual.md (part 1 of 2)\n````\ncode with ``` inside\n````\n",
  "Question:",
].join("\n");

test("parseBlocks reads the prompt blocks in rank order, including longer fences", () => {
  const b = V.parseBlocks(CTX);
  assert.deepStrictEqual(b.map((x) => [x.rank, x.file, x.part, x.of]), [[1, "library-membership.md", 2, 3], [2, "ferry-timetable.txt", 1, 2], [3, "kiln-manual.md", 1, 2]]);
  assert.match(b[0].text, /8 books/);
  assert.match(b[2].text, /code with ``` inside/);
});

test("parseBlocks reads the new passage label too (2026-12-09 rewrite of the prompt)", () => {
  const ctx = ["Below are passages ...\n", 'Passage 1, from the file "a b.md" (part 2 of 3):\n```\nfirst text\n```\n', 'Passage 2, from the file "x.txt" (part 1 of 1):\n````\nwith ``` inside\n````\n', "Question:"].join("\n");
  const b = V.parseBlocks(ctx);
  assert.deepStrictEqual(b.map((x) => [x.rank, x.file, x.part, x.of, x.text]), [[1, "a b.md", 2, 3, "first text"], [2, "x.txt", 1, 1, "with ``` inside"]]);
});

test("scoreAt: right file and fact at top-k, and a wrong rank is a miss (planted-bug check)", () => {
  const b = V.parseBlocks(CTX);
  const q = { file: "ferry-timetable.txt", facts: ["35 minutes"] };
  assert.deepStrictEqual(V.scoreAt(q, b, 1), { file: false, fact: false }, "rank 2 is not in the top 1");
  assert.deepStrictEqual(V.scoreAt(q, b, 2), { file: true, fact: true });
  // the right file with the wrong passage: file hit, fact miss
  assert.deepStrictEqual(V.scoreAt({ file: "ferry-timetable.txt", facts: ["120 passengers"] }, b, 4), { file: true, fact: false });
  // nothing retrieved: both miss, never a throw
  assert.deepStrictEqual(V.scoreAt(q, [], 4), { file: false, fact: false });
});

test("tally counts per k and per group and lists the misses", () => {
  const rows = [
    { id: "F01", type: "factual", top1: { file: true, fact: true }, top2: { file: true, fact: true }, top4: { file: true, fact: true } },
    { id: "R01", type: "reworded", top1: { file: false, fact: false }, top2: { file: false, fact: false }, top4: { file: true, fact: false } },
  ];
  const t = V.tally(rows);
  assert.deepStrictEqual([t.top1.file, t.top4.file, t.top4.fact], [1, 2, 1]);
  assert.deepStrictEqual(t.missed_fact_top4, ["R01"]);
  assert.strictEqual(t.by_group.reworded.top4.fact, 0);
});

test("mmprojSha finds the hash of the SmolVLM image encoder in src/catalog/data.json", () => {
  const p = path.join(__dirname, "..", "src", "catalog", "data.json");
  if (!fs.existsSync(p)) return;
  assert.strictEqual(V.mmprojSha(fs.readFileSync(p, "utf8"), "smolvlm-500m"), "4b2fca922e549e9b9608f4ba56f93565dd5220e935ba5570a2a864a0fcc988a6");
  assert.strictEqual(V.mmprojSha("nothing here", "smolvlm-500m"), null);
});

test("the report section round-trips vision-docs.json and renders the hit-rate table", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vd-"));
  assert.strictEqual(V.section(dir).vision_docs.status, "not run");
  const hits = { answerable: 25, top1: { file: 19, fact: 15 }, top2: { file: 23, fact: 22 }, top4: { file: 25, fact: 23 }, by_group: { factual: { n: 10, top4: { file: 10, fact: 10 } } }, missed_fact_top4: ["F02"], missed_file_top4: [] };
  fs.writeFileSync(path.join(dir, "vision-docs.json"), JSON.stringify({ schema: V.SCHEMA, platform: "linux", arch: "x64", summary: { passed: 3, failed: 1, skipped: 0 }, steps: [{ name: "s", ok: false, detail: "d" }], notes: [], parts: { docs: { corpus: { files: 8, answerable: 25, note: "n" }, windows_d142: V.WINDOWS_D142, variants: { words_only: { how: "words", index: { files: 8, passages: 30 }, hits } } } } }));
  const s = V.section(dir);
  assert.strictEqual(s.vision_docs.status, "measured");
  const L = [];
  V.render(L, s);
  const text = L.join("\n");
  assert.match(text, /\| words_only \(words\) \| 8 \/ 30 \| 19 \/ 15 \| 23 \/ 22 \| 25 \/ 23 \| F02 \|/);
  assert.match(text, /FAIL: s -- d/);
});

test("the diag_image lines reach the human summary only when the diagnostic ran (planted-bug check)", () => {
  const mk = (extra) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vd-"));
    fs.writeFileSync(path.join(dir, "vision-docs.json"), JSON.stringify({ schema: V.SCHEMA, platform: "linux", arch: "arm64", summary: { passed: 1, failed: 0, skipped: 0 }, steps: [], parts: { vision: { routes: {} } }, ...extra }));
    const L = [];
    V.render(L, V.section(dir));
    return L.join("\n");
  };
  const on = mk({ diag_image: ["[v1] diag image child: round trip 1.20s, inside the child: decode 0.010s (512x512), tiles 0.020s", "[native] diag media tower: 64 vector(s) in 14.50s (ok)"] });
  assert.match(on, /diag media tower: 64 vector\(s\) in 14\.50s/);
  assert.match(on, /diag image child: round trip 1\.20s/);
  assert.doesNotMatch(mk({}), /diag_image|diag media tower/);
});

test("finish(): the diag_image lines are read through the options it receives (regression: `opts is not defined` on a real runner)", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vd-finish-"));
  try {
    const mk = () => ({ steps: [], notes: [] });
    const app = { token: "t", log: () => "[v1] diag image child: round trip 1.20s\n[native] diag media tower: 64 vector(s) in 14.50s\nother line", stop: async () => ({ code: 0 }) };
    const redact = (s) => s;
    const on = await V.finish(mk(), dir, path.join(dir, "home"), path.join(dir, "work"), false, app, redact, [], { diagImage: true });
    assert.equal(on.diag_image.length, 2);
    const off = await V.finish(mk(), dir, path.join(dir, "home"), path.join(dir, "work"), false, app, redact, [], {});
    assert.equal(off.diag_image, undefined);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("waitIndexJob waits for the new index to be listed, not only for a job that is not running (ARM64 race)", async () => {
  // the state still shows the PREVIOUS job (another id, finished) and no new index for 2 polls, then the index appears
  const seq = [
    { job: { id: "old", state: "done" }, indexes: [{ id: "old", files: 8 }] },
    { job: { id: "old", state: "done" }, indexes: [{ id: "old", files: 8 }] },
    { job: { id: "new", state: "running" }, indexes: [{ id: "old", files: 8 }] },
    { job: { id: "new", state: "done" }, indexes: [{ id: "old", files: 8 }, { id: "new", files: 3 }] },
  ];
  let k = 0, sleeps = 0;
  const s = await V.waitIndexJob(async () => seq[Math.min(k++, seq.length - 1)], () => "new", async () => { sleeps++; });
  assert.equal((s.indexes.find((x) => x.id === "new") || {}).files, 3, "it must return the state that lists the new index");
  assert.equal(sleeps, 3, "it polled 3 times before the index was listed and finished");
});

test("waitIndexJob gives a reason when the index never appears (and the old logic would have returned at once)", async () => {
  const stale = { job: { id: "old", state: "done" }, indexes: [{ id: "old", files: 8 }] };
  await assert.rejects(V.waitIndexJob(async () => stale, () => "new", async () => {}, 5), /did not appear.*"old".*1 index/);
  // teeth: the old condition returned this stale state at once, which is the bug
  const oldLogic = (s, id) => !s.job || s.job.id !== id || s.job.state !== "running";
  assert.equal(oldLogic(stale, "new"), true);
});
