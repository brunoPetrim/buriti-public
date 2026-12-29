// Tests of tools/ci-compare.js (metrics, verdicts, machine facts, report section) and of the pure parts and the HTTP shapes of
// tools/ci-compare-run.js (against fakes: no llama.cpp, no model, no network). Run: node --test tools/ci-compare.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const http = require("http");
const C = require("./ci-compare.js");
const R = require("./ci-compare-run.js");

const near = (a, b, e = 1e-6) => assert.ok(Math.abs(a - b) <= e, `${a} is not within ${e} of ${b}`);
const tok = (s, lp) => ({ token: s, bytes: [...Buffer.from(s)], lp });
const top = (arr) => arr.map(([s, lp]) => tok(s, lp));

// ---------- logits
test("identical top-k: zero difference, top-1 and order identical, KL 0", () => {
  const a = top([["a", -0.1], ["b", -2], ["c", -3]]);
  const s = C.positionStats(a, a, { k: 3 });
  assert.strictEqual(s.mean_abs, 0);
  assert.strictEqual(s.max_abs, 0);
  near(s.kl, 0);
  assert.ok(s.top1 && s.same_order);
  assert.strictEqual(s.overlap, 1);
});
test("a shift of 0.5 on every token gives mean 0.5 and max 0.5; a swapped top-1 is detected", () => {
  const ref = top([["a", -0.1], ["b", -2], ["c", -3]]);
  const own = top([["a", -0.6], ["b", -2.5], ["c", -3.5]]);
  const s = C.positionStats(own, ref, { k: 3 });
  near(s.mean_abs, 0.5); near(s.max_abs, 0.5);
  const sw = C.positionStats(top([["b", -0.5], ["a", -0.7]]), top([["a", -0.5], ["b", -0.7]]), { k: 2 });
  assert.strictEqual(sw.top1, false);
  assert.strictEqual(sw.same_order, false);
  assert.strictEqual(sw.overlap, 1);
});
test("tokens are matched by bytes, or by text when there are no bytes; a token that only one side lists lowers the overlap, not the difference", () => {
  const own = top([["a", -0.1], ["b", -1], ["z", -2]]);
  const ref = top([["a", -0.1], ["b", -1], ["y", -2]]);
  const s = C.positionStats(own, ref, { k: 3 });
  assert.strictEqual(s.common, 2);
  near(s.overlap, 2 / 3);
  assert.strictEqual(s.max_abs, 0);
  const noBytes = C.positionStats([{ token: "a", lp: -1 }, { token: "b", lp: -2 }], [{ token: "a", lp: -1.2 }, { token: "b", lp: -2 }], { k: 2, mode: "string" });
  near(noBytes.max_abs, 0.2);
});
test("aggregate: means, the maximum, top-1 counts and the overlap", () => {
  const ref = top([["a", -0.1], ["b", -2]]);
  const s1 = C.positionStats(top([["a", -0.2], ["b", -2.2]]), ref, { k: 2 });
  const s2 = C.positionStats(top([["b", -0.2], ["a", -2.2]]), ref, { k: 2 });
  const g = C.aggregate([s1, s2, null], 2);
  assert.strictEqual(g.positions, 2);
  assert.strictEqual(g.top1, "1/2");
  assert.strictEqual(g.top1_pct, 50);
  assert.strictEqual(g.same_order_pct, 50);
  near(g.mean_abs_dlogprob, (0.15 + (Math.abs(-0.2 - -2) + Math.abs(-2.2 - -0.1)) / 2) / 2, 1e-3);
});
test("error ratio is own / llama.cpp, and refuses a zero denominator", () => {
  assert.strictEqual(C.errorRatio({ mean_abs_dlogprob: 0.12 }, { mean_abs_dlogprob: 0.1 }), 1.2);
  assert.strictEqual(C.errorRatio({ mean_abs_dlogprob: 0.1 }, { mean_abs_dlogprob: 0 }), null);
  assert.strictEqual(C.errorRatio(null, { mean_abs_dlogprob: 0.1 }), null);
});
test("verdicts: float tolerance, quantization noise, error ratio, tokens", () => {
  assert.match(C.logitsVerdictFloat({ positions: 5, max_abs_dlogprob: 0.004, mean_abs_dlogprob: 0.002, top1_pct: 100 }), /^matches/);
  assert.match(C.logitsVerdictFloat({ positions: 5, max_abs_dlogprob: 0.2, mean_abs_dlogprob: 0.04, top1_pct: 100 }), /^close/);
  assert.match(C.logitsVerdictFloat({ positions: 5, max_abs_dlogprob: 0.9, mean_abs_dlogprob: 0.3, top1_pct: 60 }), /^DIFFERS/);
  assert.match(C.logitsVerdictQuant({ positions: 5, mean_abs_dlogprob: 0.1, top1_pct: 100 }), /^within/);
  assert.match(C.logitsVerdictQuant({ positions: 5, mean_abs_dlogprob: 0.9, top1_pct: 100 }), /^LARGER/);
  // the Qwen3 case of 2026-12-20: chat 5/5 alone looked fine, the text set differed in 2 of 12
  const both = C.combineLogits({ positions: 5, mean_abs_dlogprob: 0.22, max_abs_dlogprob: 0.69, top1_pct: 100 }, { positions: 12, mean_abs_dlogprob: 0.11, max_abs_dlogprob: 0.58, top1_pct: 83.3 });
  assert.deepStrictEqual([both.positions, both.max_abs_dlogprob, both.top1_pct], [17, 0.69, 88.2]);
  assert.match(C.logitsVerdictQuant(both), /^top-1 differs/);
  assert.strictEqual(C.combineLogits(null, undefined), null);
  assert.match(C.logitsVerdictQuant({ positions: 5, mean_abs_dlogprob: 0.4, top1_pct: 100 }), /upper end/);
  assert.match(C.errorRatioVerdict(1.03), /^equal/);
  assert.match(C.errorRatioVerdict(1.6), /FURTHER/);
  assert.match(C.errorRatioVerdict(0.5), /closer/);
  assert.strictEqual(C.tokensVerdict({ texts_total: 11, texts_identical: 11, chat_total: 3, chat_identical: 3 }), "identical");
  assert.match(C.tokensVerdict({ texts_total: 11, texts_identical: 10, chat_total: 3, chat_identical: 3 }), /DIFFERS in 1 of 14/);
  assert.strictEqual(C.tokensVerdict({ status: "skipped" }), "not run");
});

// ---------- speed
test("ratioSummary: medians, ratio of medians, spread; an invalid round is dropped", () => {
  const rounds = [{ llama: 100, own: 110 }, { llama: 80, own: 84 }, { llama: 90, own: 99 }, { llama: null, own: 5 }, { llama: 100, own: 0 }];
  const s = C.ratioSummary(rounds);
  assert.strictEqual(s.n, 3);
  assert.strictEqual(s.llama_median_tok_s_noise, 90);
  assert.strictEqual(s.own_median_tok_s_noise, 99);
  assert.strictEqual(s.ratio_of_medians_pct, 110);
  assert.strictEqual(s.ratio_median_of_rounds_pct, 110);
  assert.strictEqual(s.ratio_min_pct, 105);
  assert.strictEqual(s.ratio_max_pct, 110);
  near(s.spread_pct, (5 / 110) * 100, 0.1);
  assert.strictEqual(C.ratioSummary([]).n, 0);
});
test("speed label: ahead / level / behind, and a wide spread says unreliable", () => {
  assert.strictEqual(C.speedLabel(120, 5), "ahead");
  assert.strictEqual(C.speedLabel(100, 5), "level");
  assert.strictEqual(C.speedLabel(80, 5), "behind");
  assert.match(C.speedLabel(100, 40), /unreliable/);
  assert.strictEqual(C.speedLabel(null, null), "not measured");
});

// ---------- vectors and rankings
test("cosine, spearman and the score scale", () => {
  near(C.cosine([1, 0], [1, 0]), 1);
  near(C.cosine([1, 0], [0, 1]), 0);
  near(C.cosine([1, 2, 3], [2, 4, 6]), 1);
  assert.strictEqual(C.cosine([1], [1, 2]), null);
  assert.strictEqual(C.cosine([0, 0], [1, 1]), null);
  near(C.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1);
  near(C.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  near(C.spearman([1, 1, 2], [1, 1, 2]), 1);
  assert.strictEqual(C.scoreScale([-3.2, 0.4, 6.1]).scale, "logit");
  assert.strictEqual(C.scoreScale([0.1, 0.9, 0.5]).scale, "probability-like");
  assert.strictEqual(C.scoreScale([]).scale, "unknown");
  near(C.sigmoid(0), 0.5);
});

// ---------- machine facts
const X86 = "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) Platinum 8272CL CPU @ 2.60GHz\nflags\t\t: fpu vme sse sse2 ssse3 fma cx16 avx f16c avx2 bmi1 avx512f avx512bw avx512_vnni\n";
const ARM = "processor\t: 0\nBogoMIPS\t: 2100.00\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp\nCPU implementer\t: 0x41\n";
test("/proc/cpuinfo of x86 and of ARM64 Linux", () => {
  const x = C.parseCpuInfo(X86);
  assert.strictEqual(x.model, "Intel(R) Xeon(R) Platinum 8272CL CPU @ 2.60GHz");
  assert.deepStrictEqual([x.flags.avx2, x.flags.fma, x.flags.f16c, x.flags.avx512f, x.flags.avx512_vnni, x.flags.avx_vnni], [true, true, true, true, true, false]);
  const a = C.parseCpuInfo(ARM);
  assert.strictEqual(a.model, null, "ARM Linux has no model name in /proc/cpuinfo");
  assert.deepStrictEqual([a.flags.neon, a.flags.dotprod, a.flags.fp16, a.flags.i8mm, a.flags.sve], [true, true, true, false, false]);
  assert.strictEqual(C.parseLscpuModel("Architecture: aarch64\nModel name:          Neoverse-N2\n"), "Neoverse-N2");
});
test("macOS sysctl keys", () => {
  const s = C.parseSysctl("machdep.cpu.brand_string: Apple M1 (Virtual)\nhw.ncpu: 3\nhw.memsize: 7516192768\nhw.optional.neon: 1\nhw.optional.arm.FEAT_DotProd: 1\nhw.optional.arm.FEAT_I8MM: 0\n");
  assert.strictEqual(s.model, "Apple M1 (Virtual)");
  assert.deepStrictEqual([s.flags.neon, s.flags.dotprod, s.flags.i8mm], [true, true, false]);
  assert.strictEqual(s.ncpu, 3);
});
test("collectMachine on Linux x86, Linux ARM (model from lscpu) and macOS, with fake readers", () => {
  const cpus = [{ model: "x" }, { model: "x" }, { model: "x" }, { model: "x" }];
  const lx = C.collectMachine({ platform: "linux", arch: "x64", cpus, totalmem: 16 * 2 ** 30, readFile: () => X86, run: () => null });
  assert.strictEqual(lx.logical_cores, 4);
  assert.strictEqual(lx.ram_gib, 16);
  assert.ok(lx.cpu_flags_present.includes("AVX2") && lx.cpu_flags_present.includes("AVX512F"));
  const la = C.collectMachine({ platform: "linux", arch: "arm64", cpus, totalmem: 16 * 2 ** 30, readFile: () => ARM, run: (c) => (c === "lscpu" ? "Model name: Neoverse-N2\n" : null) });
  assert.strictEqual(la.cpu_model, "Neoverse-N2");
  assert.ok(la.cpu_flags_present.includes("NEON") && la.cpu_flags_present.includes("DOTPROD"));
  const mac = C.collectMachine({ platform: "darwin", arch: "arm64", cpus: cpus.slice(0, 3), totalmem: 7 * 2 ** 30, readFile: () => null, run: (c, a) => ({ "machdep.cpu.brand_string": "Apple M1 (Virtual)", "hw.optional.neon": "1", "hw.optional.arm.FEAT_DotProd": "1" }[a[1]] ?? "0") });
  assert.strictEqual(mac.cpu_model, "Apple M1 (Virtual)");
  assert.strictEqual(mac.logical_cores, 3);
  assert.ok(mac.cpu_flags_present.includes("NEON"));
});

// ---------- the report section
test("readComparison reads compare.json, refuses another schema, and a missing file is 'not run'", () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "cmp-"));
  assert.strictEqual(C.readComparison(d).status, "not run");
  fs.writeFileSync(path.join(d, "compare.json"), JSON.stringify({ schema: "other" }));
  assert.strictEqual(C.readComparison(d).status, "unreadable");
  fs.writeFileSync(path.join(d, "compare.json"), JSON.stringify({ schema: C.SCHEMA, suite: "dense", models: [] }));
  const r = C.readComparison(d);
  assert.strictEqual(r.status, "measured");
  assert.ok(r.not_covered.length >= 5);
  fs.writeFileSync(path.join(d, "compare.json"), "{broken");
  assert.strictEqual(C.readComparison(d).status, "unreadable");
});
test("renderComparisonMd prints machine, verdicts and the speed ratios", () => {
  const md = C.renderComparisonMd({
    status: "measured", suite: "dense", llama_cpp: { tag: "b13683", asset: "a.tar.gz", sha256_verified: true, members: 62 }, machine: { cpu_model: "Fake CPU", platform: "linux", arch: "x64", logical_cores: 4, ram_gib: 16, cpu_flags_present: ["AVX2"] }, conditions: { threads: 4, summary: "s" },
    models: [{ id: "m", title: "Model M", variants: [{ label: "Q4_K_M", file: "m.gguf", verdicts: { tokens: "identical", logits: "within", speed: "prefill 120%" }, tokens: { texts_total: 11, texts_identical: 11, chat_total: 3, chat_identical: 3 }, logits: { chat: { positions: 5, k: 10, mean_abs_dlogprob: 0.1, max_abs_dlogprob: 0.4, kl_mean: 0.01, top1: "5/5", top1_pct: 100, topk_overlap_pct: 98, same_order_pct: 80 } }, speed: { status: "measured", prefill: { n: 5, ratio_of_medians_pct: 120, ratio_min_pct: 110, ratio_max_pct: 130, spread_pct: 17, llama_median_tok_s_noise: 100, own_median_tok_s_noise: 120 }, generation: { n: 5, ratio_of_medians_pct: 99, ratio_min_pct: 95, ratio_max_pct: 101, spread_pct: 6, llama_median_tok_s_noise: 30, own_median_tok_s_noise: 29.7 } } }] }],
  }).join("\n");
  assert.match(md, /Fake CPU/);
  assert.match(md, /prefill: 120% of llama.cpp/);
  assert.match(md, /tokens identical/);
  assert.match(md, /only llama-server and llama-bench were started/);
});

// ---------- the runner: plan, positions, comparison of both sides
test("plan: the matrix has one entry per (model, platform); a subset; unknown models refused; Mistral and macOS are opt-in", () => {
  const models = require("./ci-compare-models.json").models;
  const d = R.planMatrix(models, { suite: "dense" });
  assert.strictEqual(d.include.length, 12);
  assert.deepStrictEqual([...new Set(d.include.map((x) => x.os))].sort(), ["macos-15", "ubuntu-24.04-arm", "ubuntu-latest"]);
  assert.strictEqual(R.planMatrix(models, { suite: "dense", models: "qwen3-0.6b" }).include.length, 3);
  assert.throws(() => R.planMatrix(models, { suite: "dense", models: "nope" }), /unknown model/);
  assert.throws(() => R.planMatrix(models, { suite: "dense", models: "olmoe-1b-7b" }), /unknown model/, "a model of another suite");
  const c = R.planMatrix(models, { suite: "moe-code" });
  assert.ok(!c.include.some((x) => x.model === "mistral-7b-v0.3"), "Mistral is opt-in");
  assert.ok(!c.include.some((x) => x.os === "macos-15"), "macOS is opt-in for the code/MoE suite");
  assert.ok(!c.include.some((x) => x.model === "olmoe-1b-7b" && x.os === "macos-15"));
  const m = R.planMatrix(models, { suite: "moe-code", mistral: true, macos: true });
  assert.ok(m.include.some((x) => x.model === "mistral-7b-v0.3" && x.os === "ubuntu-latest"));
  assert.ok(!m.include.some((x) => x.model === "mistral-7b-v0.3" && x.os === "macos-15"), "Mistral 7B never on the 7 GB macOS runner");
  assert.ok(!m.include.some((x) => x.model === "olmoe-1b-7b" && x.os === "macos-15"), "OLMoE never on the 7 GB macOS runner");
});
test("every model file of the manifest has a 64-hex hash, a size and an https Hugging Face URL", () => {
  const models = require("./ci-compare-models.json").models;
  for (const [id, m] of Object.entries(models)) for (const [l, f] of Object.entries(m.files)) {
    assert.match(f.sha256, /^[0-9a-f]{64}$/, `${id} ${l}`);
    assert.ok(f.bytes > 1e6, `${id} ${l} size`);
    assert.match(f.url, /^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/resolve\/main\/[^/]+\.gguf$/, `${id} ${l}`);
    assert.match(f.source, /^(catalog:|hub:)/);
  }
});
test("positions: every text is cut at word boundaries and the full text is last; a chat position for each conversation", () => {
  const p = R.buildPlan({});
  assert.ok(p.texts.length >= 8 && p.chats.length === 5);
  const t0 = p.texts.filter((t) => t.id.startsWith("t0."));
  assert.ok(t0.some((t) => t.text === R.LOGIT_TEXTS[0]));
  for (const t of t0) assert.ok(R.LOGIT_TEXTS[0].startsWith(t.text));
  assert.strictEqual(R.buildPlan({ no_chat_template: true }).chats.length, 0);
  assert.deepStrictEqual(R.cutWords("a b", [0.4]), ["a b"], "too short to cut");
});
test("compareLogits: a position whose prompt-token counts differ is excluded and named, not counted", () => {
  const plan = { texts: [{ id: "t0" }, { id: "t1" }], chats: [{ id: "c0" }] };
  const a = top([["a", -0.1], ["b", -2]]);
  const own = { text: { t0: { prompt_tokens: 5, top: a }, t1: { prompt_tokens: 6, top: a } }, chat: { c0: { prompt_tokens: 9, top: a } } };
  const llama = { text: { t0: { prompt_tokens: 5, top: a }, t1: { prompt_tokens: 7, top: a } }, chat: { c0: { prompt_tokens: 9, top: a } } };
  const r = R.compareLogits(own, llama, plan);
  assert.strictEqual(r.logits.text.positions, 1);
  assert.strictEqual(r.logits.chat.positions, 1);
  assert.match(r.excluded[0], /t1: prompt tokens differ \(own 6, llama.cpp 7\)/);
});
test("TEETH: compareLogits sees a planted 0.5 error and a swapped top-1", () => {
  const plan = { texts: [], chats: [{ id: "c0" }, { id: "c1" }] };
  const ref = top([["a", -0.1], ["b", -2], ["c", -3]]);
  const bad = top([["b", -0.4], ["a", -0.6], ["c", -3.5]]);
  const r = R.compareLogits({ text: {}, chat: { c0: { prompt_tokens: 1, top: ref }, c1: { prompt_tokens: 1, top: bad } } }, { text: {}, chat: { c0: { prompt_tokens: 1, top: ref }, c1: { prompt_tokens: 1, top: ref } } }, plan);
  assert.strictEqual(r.logits.chat.top1, "1/2");
  assert.ok(r.logits.chat.max_abs_dlogprob >= 1.4, "the planted error must show: " + r.logits.chat.max_abs_dlogprob);
  assert.match(C.logitsVerdictQuant(r.logits.chat), /LARGER/);
});
test("compareTokens: identical ids pass; one differing text and one differing chat prompt are counted and the first is shown", () => {
  const llama = { texts: ["1,2", "3,4", "5"], chats: ["9,9", "8"] };
  const same = R.compareTokens({ texts: { 0: "1,2", 1: "3,4", 2: "5" }, chats: { 0: "9,9", 1: "8" } }, llama, {});
  assert.strictEqual(C.tokensVerdict(same), "identical");
  const diff = R.compareTokens({ texts: { 0: "1,2", 1: "3,5", 2: "5" }, chats: { 0: "9,9", 1: "7" } }, llama, {});
  assert.match(C.tokensVerdict(diff), /DIFFERS in 2 of 5/);
  assert.match(diff.first_difference, /text 1/);
  const nochat = R.compareTokens({ texts: { 0: "1,2", 1: "3,4", 2: "5" }, chats: {} }, { texts: llama.texts, chats: [] }, { no_chat_template: true });
  assert.strictEqual(nochat.chat_total, 0);
});
test("the prefill prompt is different in every round (no cache hit) and long enough", () => {
  assert.notStrictEqual(R.prefillPrompt(1), R.prefillPrompt(2));
  assert.ok(R.prefillPrompt(1).length > 2000);
  assert.strictEqual(R.TOKEN_TEXTS.length, 11);
  assert.strictEqual(R.TOKEN_CONVS.length, 3);
});

// ---------- the own engine over HTTP, against a fake application
function fakeApp(handler) {
  return new Promise((resolve) => {
    const s = http.createServer((req, res) => {
      let b = "";
      req.on("data", (c) => (b += c));
      req.on("end", () => handler(req, b ? JSON.parse(b) : undefined, res));
    });
    s.listen(0, "127.0.0.1", () => resolve(s));
  });
}
async function ownFor(server) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "own-"));
  fs.writeFileSync(path.join(home, "api-key.txt"), "k".repeat(24));
  const app = new R.OwnApp({ exe: "x", home, threads: 2 });
  app.app = { token: "tok123", stop: async () => ({ code: 0 }), log: () => "" };
  app.base = `http://127.0.0.1:${server.address().port}`;
  return app;
}
const json = (res, o, status = 200) => { res.writeHead(status, { "content-type": "application/json" }); res.end(JSON.stringify(o)); };
test("OwnApp: chat and completion logprobs are read from the /v1 shapes; the key goes in the Authorization header", async () => {
  const seen = [];
  const srv = await fakeApp((req, body, res) => {
    seen.push([req.url, req.headers.authorization, body]);
    if (req.url === "/v1/chat/completions") return json(res, { usage: { prompt_tokens: 12 }, choices: [{ logprobs: { content: [{ token: "x", top_logprobs: [{ token: "x", logprob: -0.2, bytes: [120] }, { token: "y", logprob: -2, bytes: [121] }] }] } }] });
    if (req.url === "/v1/completions") return json(res, { usage: { prompt_tokens: 4 }, choices: [{ text: "x", logprobs: { tokens: ["x"], top_logprobs: [{ " Paris": -0.3, " the": -2.5 }] } }] });
    json(res, {}, 404);
  });
  const app = await ownFor(srv);
  const c = await app.chatTop([{ role: "user", content: "hi" }], 20);
  assert.strictEqual(c.prompt_tokens, 12);
  assert.deepStrictEqual(c.top.map((t) => t.lp), [-0.2, -2]);
  const t = await app.textTop("The capital of France is", 5);
  assert.deepStrictEqual(t.top.map((x) => x.token), [" Paris", " the"]);
  assert.strictEqual(seen[0][1], "Bearer " + "k".repeat(24));
  assert.deepStrictEqual([seen[0][2].max_tokens, seen[0][2].temperature, seen[0][2].logprobs, seen[0][2].top_logprobs], [1, 0, true, 20]);
  assert.strictEqual(seen[1][2].logprobs, 5);
  srv.close();
});
test("OwnApp: the streamed completion gives the first/last chunk times and the usage; embeddings and rerank are put back in order", async () => {
  const srv = await fakeApp((req, body, res) => {
    if (req.url === "/v1/completions") {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write('data: {"choices":[{"text":"a"}]}\n\n');
      setTimeout(() => { res.write('data: {"choices":[{"text":"b"}]}\n\n'); res.write('data: {"choices":[],"usage":{"prompt_tokens":560,"completion_tokens":2}}\n\ndata: [DONE]\n\n'); res.end(); }, 120);
      return;
    }
    if (req.url === "/v1/embeddings") return json(res, { data: [{ index: 1, embedding: [0, 1] }, { index: 0, embedding: [1, 0] }] });
    if (req.url === "/v1/rerank") return json(res, { results: [{ index: 1, relevance_score: 0.9 }, { index: 0, relevance_score: 0.1 }] });
    json(res, {}, 404);
  });
  const app = await ownFor(srv);
  const s = await app.streamCompletion("p", 2);
  assert.strictEqual(s.chunks, 2);
  assert.strictEqual(s.usage.prompt_tokens, 560);
  assert.ok(s.last_ms - s.first_ms >= 90, "the two chunks are 120 ms apart: " + (s.last_ms - s.first_ms));
  assert.deepStrictEqual(await app.embeddings("m.gguf", ["a", "b"]), [[1, 0], [0, 1]]);
  assert.deepStrictEqual(await app.rerank("m.gguf", "q", ["d0", "d1"]), [0.1, 0.9]);
  srv.close();
});
test("OwnApp: an HTTP error is an error with the status, not a silent empty result", async () => {
  const srv = await fakeApp((req, body, res) => json(res, { error: { message: "no" } }, 400));
  const app = await ownFor(srv);
  await assert.rejects(app.chatTop([{ role: "user", content: "x" }]), /HTTP 400/);
  srv.close();
});
test("ownTokenIds reads TOK / CHATIDS lines from the test output and reports a failed run", async () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "tok-"));
  const ok = path.join(d, "ok.js");
  fs.writeFileSync(ok, 'console.log("noise"); console.log("TOK 0 1,2,3"); console.log("TOK 1 4"); console.log("CHAT 0 \\"x\\""); console.log("CHATIDS 0 7,8");');
  const r = await R.ownTokenIds({ cargo: process.execPath, cargoArgs: [ok], repo: d, model: "m.gguf", texts: ["a", "b"] });
  assert.ok(r.ok);
  assert.deepStrictEqual(r.texts, { 0: "1,2,3", 1: "4" });
  assert.deepStrictEqual(r.chats, { 0: "7,8" });
  const bad = path.join(d, "bad.js");
  fs.writeFileSync(bad, 'console.error("error: could not compile"); process.exit(101);');
  const b = await R.ownTokenIds({ cargo: process.execPath, cargoArgs: [bad], repo: d, model: "m.gguf", texts: ["a"] });
  assert.strictEqual(b.ok, false);
  assert.match(b.why, /exit 101/);
});
test("command-line flags: a bare flag is on, 'false' is off, a missing one is the default (a bare --no-tokens once swallowed the next option)", () => {
  const a = ["run", "--no-tokens", "--threads", "2", "--float", "false", "--extended", "true", "--last"];
  assert.strictEqual(R.flag(a, "no-tokens"), true);
  assert.strictEqual(R.flag(a, "float", true), false);
  assert.strictEqual(R.flag(a, "extended"), true);
  assert.strictEqual(R.flag(a, "last"), true);
  assert.strictEqual(R.flag(a, "absent", true), true);
  assert.strictEqual(R.arg(a, "threads", "4"), "2");
  assert.strictEqual(R.arg(a, "absent", "d"), "d");
});

test("the runner boxes choose the platforms of the plan (default of the workflows: one model, one runner)", () => {
  const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const one = R.planMatrix(models, { suite: "dense", models: "qwen3-0.6b", oses: "ubuntu-latest" }).include;
  assert.deepStrictEqual(one.map((x) => [x.model, x.os]), [["qwen3-0.6b", "ubuntu-latest"]]);
  const two = R.planMatrix(models, { suite: "dense", models: "qwen3-0.6b", oses: "ubuntu-latest,macos-15" }).include;
  assert.deepStrictEqual(two.map((x) => x.os), ["ubuntu-latest", "macos-15"]);
  assert.throws(() => R.planMatrix(models, { suite: "dense", models: "qwen3-0.6b", oses: "windows-latest" }), /unknown runner/);
  // without the boxes (empty) the old behaviour: all platforms of the model
  assert.strictEqual(R.planMatrix(models, { suite: "dense", models: "qwen3-0.6b", oses: "" }).include.length, 3);
  // moe-code: macOS only when the box is ticked, never for a model that has no macOS platform (OLMoE)
  const moeMac = R.planMatrix(models, { suite: "moe-code", models: "olmoe-1b-7b", oses: "macos-15" }).include;
  assert.ok(moeMac.every((x) => x.os !== "macos-15" || (models[x.model].platforms || ["macos-15"]).includes("macos-15")));
});

// ---------- diagnostic switches of the own engine (neon_legacy, diag_phases)
test("diagLines keeps only the program's per-phase lines, the last N, without paths, English, short", () => {
  const log = [
    "[native] model loaded in 3.0s (4 threads)",
    "[native] NEON kernels: dotprod (sdot) (dotprod detected, self-test passed)",
    "[native] diag prefill 1.20s: multiplications 0.90s (inside: quantize activation 0.05s, transpose 0.01s) | attention 0.10s | silu 0.05s | rest 0.15s",
    "2026-12-07T10:00:01.1234567Z [native] diag: Q4_K: 0.50s, 1.20 GB of weights, 2.40 GB/s",
    "[native] diag: Q6_K: 0.20s, 0.40 GB of weights, 2.00 GB/s",
    "[native] diag: loaded /" + "home/runner/work/x/model.gguf in 1s",
    "[native] diag: path C:\\" + "Users\\x\\model.gguf",
    "[native] diag: outside the multiplications: quantize activation 0.01s, attention 0.02s, silu 0.01s, sampling 0.00s",
    "[native] prompt: 560 new tokens in 1.2s | generation: 64 tokens in 3.0s (21.33 tok/s)",
    "[native] diag: " + "x".repeat(400),
  ].join("\n");
  const all = R.diagLines(log, 100);
  assert.strictEqual(all.length, 5, "prefill, Q4_K, Q6_K, outside, the long one; the two path lines and the other lines are dropped");
  assert.ok(all.every((l) => l.startsWith("[native] diag") && l.length <= 220));
  assert.ok(all.every((l) => !/home|Users|C:/.test(l)));
  assert.ok(all.some((l) => l.startsWith("[native] diag: Q4_K")), "the timestamp prefix of the CI log is removed");
  assert.strictEqual(R.diagLines(log, 2).length, 2);
  assert.ok(R.diagLines(log, 2)[1].startsWith("[native] diag: xxxx"), "the LAST lines are kept");
  assert.deepStrictEqual(R.diagLines("", 5), []);
  assert.deepStrictEqual(R.diagLines(log, 0), []);
  assert.match(R.neonModeLine(log), /^\[native\] NEON kernels: dotprod/);
  assert.strictEqual(R.neonModeLine("nothing"), null);
  const x86 = "[native] x86 kernels: AVX2 with AVX-512 VNNI (256-bit)\n[native] model loaded in 3.0s\n[native] x86 512-bit kernels: on (1.20x of the 256-bit ones)\n";
  assert.strictEqual(R.neonModeLine(x86), "[native] x86 kernels: AVX2 with AVX-512 VNNI (256-bit) | [native] x86 512-bit kernels: on (1.20x of the 256-bit ones)");
  assert.match(R.neonModeLine("[native] prompt reading through Apple's Accelerate library (BURITI_ACCELERATE=1), 32 tokens per batch"), /Accelerate/);
});

test("an empty BURITI_DIAG / BURITI_NEON_MODE (a workflow input that is off) is removed: the program tests presence, not the value", () => {
  const env = { BURITI_DIAG: "", BURITI_NEON_MODE: "", BURITI_ROPE_F64: "", KEEP: "1" };
  assert.deepStrictEqual(R.normalizeDiagEnv(env), ["BURITI_DIAG", "BURITI_NEON_MODE"]);
  assert.deepStrictEqual(env, { BURITI_ROPE_F64: "", KEEP: "1" });
  const on = { BURITI_DIAG: "1", BURITI_NEON_MODE: "legacy" };
  assert.deepStrictEqual(R.normalizeDiagEnv(on), []);
  assert.deepStrictEqual(on, { BURITI_DIAG: "1", BURITI_NEON_MODE: "legacy" });
});

test("renderComparisonMd shows the NEON kernel line and the per-phase lines of a variant, and nothing when they are absent", () => {
  const base = { status: "measured", suite: "dense", llama_cpp: { tag: "b1" }, machine: {}, conditions: {}, models: [{ id: "m", title: "M", variants: [{ label: "Q4_K_M", file: "f.gguf", verdicts: {}, skipped: [] }] }], notes: [] };
  const plain = C.renderComparisonMd(base).join("\n");
  assert.ok(!/per-phase/.test(plain) && !/NEON kernels/.test(plain));
  const v = base.models[0].variants[0];
  v.neon_kernels = "[native] NEON kernels: legacy (vmull) (forced by BURITI_NEON_MODE=legacy)";
  v.own_engine_diag = ["[native] diag: Q4_K: 0.50s, 1.20 GB of weights, 2.40 GB/s", "[native] diag prefill 1.20s: multiplications 0.90s"];
  const md = C.renderComparisonMd(base).join("\n");
  assert.match(md, /own engine: \[native\] NEON kernels: legacy \(vmull\)/);
  assert.match(md, /own engine per-phase lines \(BURITI_DIAG=1, the last 2/);
  assert.match(md, /\[native\] diag: Q4_K: 0\.50s/);
});

// ---- WordPiece embedders (runEmbed, `wordpiece: true`): pinned revision, dump_encoder, the two comparison scripts ----
test("WordPiece embedders: pinned revision URL, both dumps from dump_encoder, and the scripts report identical / DIFFER", async () => {
  const R = require("./ci-compare-run.js");
  const http = require("node:http"), os = require("node:os"), fs = require("node:fs"), path = require("node:path");
  const u = "https://huggingface.co/a/b/resolve/main/f.gguf";
  assert.strictEqual(R.pinnedUrl({ url: u, revision: "abc" }), "https://huggingface.co/a/b/resolve/abc/f.gguf");
  assert.strictEqual(R.pinnedUrl({ url: u }), u);
  const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const wp = Object.values(models).filter((m) => m.wordpiece);
  assert.strictEqual(wp.length, 3);
  for (const m of wp) assert.match(m.files.Q8_0.revision, /^[0-9a-f]{40}$/);

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "wp-"));
  const texts = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures", "wordpiece-texts.json"), "utf8"));
  // a stand-in for cargo: writes what dump_encoder would write
  const fake = path.join(dir, "fake.js");
  fs.writeFileSync(fake, `const fs=require("fs");const t=JSON.parse(fs.readFileSync(process.env.BURITI_TEST_FILE,"utf8"));fs.writeFileSync(process.env.BURITI_TEST_OUT,JSON.stringify(t.map((text)=>process.env.BURITI_TEST_MODE==="tokens"?{text,ids:[1,2]}:{text,n_tokens:2,vector:[1,0]})));`);
  const d = await R.ownEncoderDumps({ cargo: process.execPath, cargoArgs: [fake], repo: dir, model: "m.gguf", dir });
  assert.strictEqual(d.ok, true, d.why);
  const bad = await R.ownEncoderDumps({ cargo: process.execPath, cargoArgs: ["-e", "process.exit(3)"], repo: dir, model: "m.gguf", dir: fs.mkdtempSync(path.join(dir, "x-")) });
  assert.strictEqual(bad.ok, false);

  let ids = [1, 2];
  const server = http.createServer((req, res) => { req.resume(); req.on("end", () => { res.end(JSON.stringify(req.url === "/tokenize" ? { tokens: ids } : { data: [{ embedding: [1, 0] }], usage: { prompt_tokens: 2 } })); }); });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    const s = { port: server.address().port, base: `http://127.0.0.1:${server.address().port}` };
    const same = await R.compareWordpiece(s, d.files);
    assert.deepStrictEqual([same.token_ids.exit, same.vectors.exit], [0, 0]);
    assert.match(same.token_ids.lines.join("\n"), new RegExp(`all ${texts.length} texts give identical ids`));
    assert.match(R.wordpieceVerdict(same), /token ids identical, hard texts all at cosine/);
    ids = [1, 3];
    const diff = await R.compareWordpiece(s, d.files);
    assert.strictEqual(diff.token_ids.exit, 1);
    assert.match(R.wordpieceVerdict(diff), /token ids DIFFER/);
  } finally { server.close(); fs.rmSync(dir, { recursive: true, force: true }); }
});
