// Tests of the pure parts of tools/ci-big.js (the manifest rules, the plan, the result notice), of the way tools/ci-compare-run.js reads
// tools/ci-big-manifest.json, and static checks of compare-llama-big.yml. Nothing is downloaded, built or started.
// Run: node --test tools/ci-big.test.js      Planted bugs: BURITI_PLANT_A76_BIG=1..6 (each makes at least one test here fail).
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs"), path = require("path");
const B = require("./ci-big.js");

const root = path.join(__dirname, "..");
const manifest = () => JSON.parse(fs.readFileSync(B.MANIFEST, "utf8"));
const catalogPath = path.join(root, "src", "catalog", "data.json");
const catalog = () => (fs.existsSync(catalogPath) ? JSON.parse(fs.readFileSync(catalogPath, "utf8")).models : null);
const baseIds = () => Object.keys(JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models);
const clone = (x) => JSON.parse(JSON.stringify(x));
const GB = 1e9;

// a well formed entry and its catalog row, for the rule tests (made-up values)
const H = "ab".repeat(32), REV = "12".repeat(20);
const row = { id: "toy-9b", file: "Toy-9B-Q4_K_M.gguf", url: "https://huggingface.co/acme/Toy-9B-GGUF/resolve/main/Toy-9B-Q4_K_M.gguf", size: 6 * GB, sha256: H };
const good = () => ({
  title: "Toy 9B (Q4_K_M, 6.00 GB)", suite: "big", kind: "chat", group: "whole", catalog_id: "toy-9b", min_ram_gib: 12, limit_minutes: 75, default_variants: ["Q4_K_M"],
  files: { Q4_K_M: { file: row.file, url: row.url, revision: REV, bytes: row.size, sha256: H, source: "catalog:toy-9b; read on a day" } },
});
const goodFloat = () => {
  const e = good();
  e.group = "float"; e.float_variant = "F16"; e.float_format = "BF16";
  e.files.F16 = { file: "Toy-9B-BF16.gguf", url: "https://huggingface.co/acme/Toy-9B-GGUF/resolve/main/Toy-9B-BF16.gguf", revision: REV, bytes: 11 * GB, sha256: "cd".repeat(32), format: "BF16", source: "hub:acme/Toy-9B-GGUF" };
  return e;
};

test("the manifest in the repository can be used: no refused entry, every file pinned, the catalog files are the catalog's own", () => {
  const c = B.checkManifest(manifest(), { catalog: catalog(), baseIds: baseIds() });
  assert.deepStrictEqual(c.problems, []);
  assert.deepStrictEqual(c.refused, []);
  const ids = Object.keys(c.usable);
  const of = (g) => ids.filter((id) => c.usable[id].group === g);
  assert.ok(of("whole").length >= 8 && of("float").length >= 5 && of("stretch").length >= 1);
  for (const id of ids) {
    const e = c.usable[id];
    for (const [label, f] of Object.entries(e.files)) {
      assert.match(f.revision, /^[0-9a-f]{40}$/, id + " " + label);
      assert.match(f.sha256, /^[0-9a-f]{64}$/, id + " " + label);
      assert.ok(!/FILL|TODO/i.test(JSON.stringify(f)), id + " " + label + " holds a placeholder");
    }
    // sizes: a compared file above 5 GB for the whole group, a float file of 12 GB or less
    const q = e.files[e.default_variants[0]];
    if (e.group === "whole") assert.ok(q.bytes > 5 * GB && q.bytes <= 10.5 * GB, id);
    if (e.group === "stretch") assert.ok(q.bytes > 10.5 * GB && q.bytes <= 15 * GB, id);
    if (e.float_variant) assert.ok(e.files.F16.bytes <= 12 * GB, id);
    // an entry near the RAM of the runner runs the own engine without the repacked copies
    if (q.bytes >= 9.5 * GB) assert.deepStrictEqual(e.own_env, { BURITI_NO_REPACK: "1" }, id);
  }
});

test("a placeholder, a missing pin or a wrong catalog value refuses the entry (and only that entry)", () => {
  const cat = [row];
  assert.deepStrictEqual(B.entryProblems("big-toy-9b", good(), cat), []);
  assert.deepStrictEqual(B.entryProblems("float-toy-9b", goodFloat(), cat), []);
  const broken = (id, edit, re) => { const e = id.startsWith("float-") ? goodFloat() : good(); edit(e); const p = B.entryProblems(id, e, cat); assert.ok(p.some((x) => re.test(x)), `${re} not in ${JSON.stringify(p)}`); };
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.sha256 = "FILL-IN"; }, /no SHA-256/);
  broken("float-toy-9b", (e) => { e.files.F16.sha256 = ""; }, /F16: no SHA-256/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.revision = "main"; }, /not pinned/);
  broken("big-toy-9b", (e) => { delete e.files.Q4_K_M.revision; }, /not pinned/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.bytes = row.size + 1; }, /not the file of the catalog row/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.sha256 = "cd".repeat(32); }, /not the file of the catalog row/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.bytes = "6000000000"; }, /no size/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.url = e.files.Q4_K_M.url.replace("https://huggingface.co", "https://example.com"); }, /address/);
  broken("big-toy-9b", (e) => { e.files.Q4_K_M.source = "catalog:other"; }, /no row other/);
  broken("big-toy-9b", (e) => { e.limit_minutes = 400; }, /limit_minutes/);
  broken("big-toy-9b", (e) => { e.own_env = { LD_PRELOAD: "x" }; }, /own_env/);
  broken("big-toy-9b", (e) => { e.parts = 2; }, /split/);
  broken("float-toy-9b", (e) => { e.files.F16.bytes = 13 * GB; }, /above 12 GB/);
  broken("float-toy-9b", (e) => { delete e.files.F16; }, /needs its float file/);
  broken("float-toy-9b", (e) => { e.float_variant = "BF16"; e.files.BF16 = e.files.F16; delete e.files.F16; }, /float_variant must be F16/);
  broken("big-toy-9b", (e) => { e.group = "float"; }, /prefix of the id and the group disagree/);
  // the other entries stay usable, and an id of the older table is refused
  const man = { schema: B.SCHEMA, models: { "big-toy-9b": good(), "big-bad": Object.assign(good(), { limit_minutes: 0 }) } };
  const c = B.checkManifest(man, { catalog: cat, baseIds: [] });
  assert.deepStrictEqual(Object.keys(c.usable), ["big-toy-9b"]);
  assert.deepStrictEqual(c.refused.map((r) => r.id), ["big-bad"]);
  assert.strictEqual(B.checkManifest(man, { catalog: cat, baseIds: ["big-toy-9b"] }).refused.length, 2);
  assert.ok(B.checkManifest({ schema: "x", models: {} }, {}).problems.length === 2);
});

test("the thinking switch of an entry: a boolean, the extra position needs it, and a gemma4 entry must ask for thinking off (llama.cpp's default writes a think turn the own engine does not)", () => {
  const p = (edit) => { const e = good(); edit(e); return B.entryProblems("big-toy-9b", e, [row]).join(" | "); };
  assert.strictEqual(p(() => {}), "");
  assert.strictEqual(p((e) => { e.thinking = false; }), "");
  assert.strictEqual(p((e) => { e.thinking = true; e.chat_thinking_extra = true; }), "");
  assert.match(p((e) => { e.thinking = "off"; }), /thinking must be true or false/);
  assert.match(p((e) => { e.chat_thinking_extra = true; }), /chat_thinking_extra must be true or false and needs thinking/);
  assert.match(p((e) => { e.arch = "gemma4"; }), /a gemma4 entry must say "thinking": false/);
  assert.match(p((e) => { e.arch = "gemma4"; e.thinking = true; }), /a gemma4 entry must say "thinking": false/);
  assert.strictEqual(p((e) => { e.arch = "gemma4"; e.thinking = false; }), "");
  // the manifest of the repository: every gemma4 entry asks for thinking off, and no other entry changed what it asks
  const m = manifest().models;
  const g4 = Object.entries(m).filter(([, e]) => e.arch === "gemma4");
  assert.ok(g4.length >= 4 && g4.every(([, e]) => e.thinking === false), g4.map(([id]) => id).join(","));
  assert.deepStrictEqual(Object.entries(m).filter(([, e]) => e.arch !== "gemma4" && ("thinking" in e || "chat_thinking_extra" in e)).map(([id]) => id), []);
  // and the runner hands the switch of the entry to the plan
  const CR = require("./ci-compare-run.js");
  const spec = CR.loadModels().models["float-gemma4-e2b"];
  assert.ok(CR.buildPlan(spec).chats.every((c) => c.thinking === false));
  assert.ok(CR.buildPlan(CR.loadModels().models["float-qwen3.5-4b"]).chats.every((c) => !("thinking" in c)));
});
const usable = () => ({
  "big-a": Object.assign(good(), { title: "A (x)" }), "big-b": Object.assign(good(), { title: "B (x)", limit_minutes: 100 }),
  "big-s": Object.assign(good(), { title: "S (x)", group: "stretch", limit_minutes: 170 }),
  "float-a": Object.assign(goodFloat(), { title: "A float (x)" }), "float-c": Object.assign(goodFloat(), { title: "C float (x)" }),
});
const idsOf = (m) => m.include.map((x) => x.model);

test("the plan: `all` never takes a stretch entry, a float control needs the float box, names are checked", () => {
  const U = usable();
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "all" })), ["big-a", "big-b"]);
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "ALL", float: "true", stretch: "true" })), ["big-a", "big-b", "float-a", "float-c"]);
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "whole, stretch", stretch: true })), ["big-a", "big-b", "big-s"]);
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "floats", float: true })), ["float-a", "float-c"]);
  assert.throws(() => B.planBig(U, [], { models: "floats" }), /needs the float box/);
  assert.throws(() => B.planBig(U, [], { models: "stretch" }), /needs the stretch box/);
  assert.throws(() => B.planBig(U, [], { models: "big-s" }), /stretch entry/);
  assert.throws(() => B.planBig(U, [], { models: "float-c" }), /float control/);
  assert.throws(() => B.planBig(U, [], { models: "c" }), /float control/);
  assert.throws(() => B.planBig(U, [], { models: "nope" }), /unknown model: nope/);
  assert.throws(() => B.planBig(U, [], { models: "" }), /no model was named/);
  assert.throws(() => B.planBig(U, [], { models: "a", oses: "windows-latest" }), /unknown runner/);
  // a bare catalog id with both kinds of entry: the float box decides
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "a" })), ["big-a"]);
  assert.deepStrictEqual(idsOf(B.planBig(U, [], { models: "a", float: "true" })), ["float-a"]);
  // the float flag of a job is on only when the entry has a float file
  const m = B.planBig(U, [], { models: "b, float-a", float: "true", oses: "ubuntu-latest,ubuntu-24.04-arm" });
  assert.deepStrictEqual(m.include.map((x) => `${x.model}:${x.os}:${x.float}`), ["big-b:ubuntu-latest:false", "big-b:ubuntu-24.04-arm:false", "float-a:ubuntu-latest:true", "float-a:ubuntu-24.04-arm:true"]);
  assert.match(m.include[0].name, /^B on Linux x86-64$/);
  assert.match(m.include[3].name, /^A float on Linux ARM64 \(with the float file\)$/);
  for (const x of m.include) assert.ok(x.limit >= 20 && x.limit <= B.MAX_STEP_MINUTES && x.job_limit > x.limit && x.job_limit <= 360);
  // a refused entry: named = an error that says why; through a group word = left out and reported
  const refused = [{ id: "big-x", problems: ["Q4_K_M: no SHA-256 (64 hex characters; a placeholder is not a hash)"] }];
  assert.throws(() => B.planBig(U, refused, { models: "x" }), /big-x is refused by the manifest check: .*no SHA-256/);
  const p = B.planBig(U, refused, { models: "whole" });
  assert.deepStrictEqual(idsOf(p), ["big-a", "big-b"]);
  assert.strictEqual(p.left_out.length, 1);
});

test("the plan of the real manifest: the words select the groups, every job fits the 360 minutes of a job", () => {
  const c = B.checkManifest(manifest(), { catalog: catalog(), baseIds: baseIds() });
  const whole = B.planBig(c.usable, c.refused, { models: "whole" });
  assert.ok(whole.include.every((x) => c.usable[x.model].group === "whole" && x.float === false));
  const all = B.planBig(c.usable, c.refused, { models: "all", float: "true" });
  assert.ok(all.include.some((x) => x.float) && !all.include.some((x) => c.usable[x.model].group === "stretch"));
  assert.deepStrictEqual(idsOf(B.planBig(c.usable, c.refused, { models: "granite-4.2-8b" })), ["big-granite-4.2-8b"]);
  assert.deepStrictEqual(idsOf(B.planBig(c.usable, c.refused, { models: "sea-lion-v5-e2b", float: "true" })), ["float-sea-lion-v5-e2b"]);
  for (const x of all.include) assert.ok(x.job_limit <= 360);
});

const comp = (edit) => {
  const c = {
    llama_cpp: { tag: "b13683" }, machine: { cpu_model: "some CPU" }, conditions: { threads: 4 },
    models: [{ id: "big-a", title: "A", variants: [{ label: "Q4_K_M", bytes: 6 * GB, skipped: [],
      tokens: { status: "measured", texts_total: 11, texts_identical: 11, chat_total: 3, chat_identical: 3, first_difference: null },
      logits: { text: { top1: "12/12", top1_pct: 100, mean_abs_dlogprob: 0.08, max_abs_dlogprob: 0.21 }, chat: { top1: "5/5", top1_pct: 100, mean_abs_dlogprob: 0.11, max_abs_dlogprob: 0.4 } },
      error_vs_float: { kind: "chat top-10", own: { mean_abs_dlogprob: 0.12 }, llama: { mean_abs_dlogprob: 0.13 }, ratio: 0.923 },
      verdicts: { logits: "within the usual quantization noise", error_ratio: "equal error (ratio 0.8 to 1.25)" } }] }],
  };
  if (edit) edit(c.models[0].variants[0], c);
  return c;
};
test("the result notice: the counts as they are, and a flag for every thing to look at", () => {
  const ok = B.summaryLines(comp());
  assert.strictEqual(ok.bad, false);
  const text = ok.lines.join("\n");
  assert.match(text, /llama\.cpp b13683, some CPU, 4 threads/);
  assert.match(text, /token ids 11 of 11, chat prompt ids 3 of 3 \(identical\)/);
  assert.match(text, /text: same first choice 12\/12, mean 0\.08, largest 0\.21/);
  assert.match(text, /own 0\.12, llama\.cpp 0\.13, ratio 0\.923/);
  assert.ok(!/LOOK AT/.test(text));
  const diff = B.summaryLines(comp((v) => { v.tokens.chat_identical = 2; v.tokens.first_difference = "chat 1: own 1,2 / llama.cpp 1,3"; }));
  assert.strictEqual(diff.bad, true);
  assert.match(diff.lines.join("\n"), /chat prompt ids 2 of 3 \(DIFFER\)/);
  assert.match(diff.lines.join("\n"), /first difference: chat 1/);
  assert.ok(!/\(identical\)/.test(diff.lines.join("\n")));
  const top = B.summaryLines(comp((v) => { v.logits.text.top1 = "11/12"; v.logits.text.top1_pct = 91.7; }));
  assert.ok(top.bad && /LOOK AT: first choice differs \(text\)/.test(top.lines.join("\n")));
  const dead = B.summaryLines(comp((v) => { delete v.logits; v.skipped = ["own engine side failed: out of memory"]; }));
  assert.ok(dead.bad && /no logits compared/.test(dead.lines.join("\n")) && /skipped: own engine side failed/.test(dead.lines.join("\n")));
  // an excluded position is said, and is not by itself a flag
  const ex = B.summaryLines(comp((v) => { v.skipped = ["position excluded: t0.0: prompt tokens differ (own 3, llama.cpp 4)"]; }));
  assert.ok(!ex.bad && /position excluded/.test(ex.lines.join("\n")));
  // 2027-01-02: the kind and the number of positions of the error against the float file, what was left out, and "not computed"
  const kind = B.summaryLines(comp((v) => { v.chat_thinking = "off on both sides (chat_template_kwargs.enable_thinking=false)"; v.error_vs_float.kind = "text top-5"; v.error_vs_float.positions = 12; v.error_vs_float.dropped_note = "5 position(s) left out because the prompt tokens differ between the runs: c0 (own 10, llama.cpp 17, float run 17)"; }));
  assert.match(kind.lines.join("\n"), /error against the float file \(text top-5, 12 positions; 5 position\(s\) left out because the prompt tokens differ between the runs: c0 [^)]*\)\): own 0\.12, llama\.cpp 0\.13, ratio 0\.923/);
  assert.match(kind.lines.join("\n"), /chat asked with thinking off on both sides/);
  const nc = B.summaryLines(comp((v) => { delete v.error_vs_float; v.error_vs_float_not_computed = "not computed: no position where the three runs read the same prompt (17 position(s) left out ...)"; v.verdicts.error_ratio = "not computed"; }));
  assert.match(nc.lines.join("\n"), /error against the float file: not computed: no position where the three runs read the same prompt/);
  assert.ok(!/ratio \d/.test(nc.lines.join("\n")), "no ratio is printed when none was computed");
  assert.strictEqual(B.summaryLines({ models: [] }).bad, true);
  assert.strictEqual(B.summaryLines(null).bad, true);
});

test("tools/ci-compare-run.js finds the entries by id, keeps its own table unchanged and plans no big entry in the older suites", () => {
  const R = require("./ci-compare-run.js");
  const all = R.loadModels().models;
  const base = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const big = manifest().models;
  for (const id of Object.keys(big)) assert.deepStrictEqual(all[id], big[id], id);
  for (const id of Object.keys(base)) assert.deepStrictEqual(all[id], base[id], id);
  assert.strictEqual(Object.keys(all).length, Object.keys(base).length + Object.keys(big).length);
  for (const suite of ["dense", "formats", "moe-code", "embed-rerank"]) {
    const m = R.planMatrix(all, { suite, models: "all", macos: true, mistral: true });
    assert.ok(m.include.length > 0 && !m.include.some((x) => /^(big|float)-/.test(x.model)), suite);
  }
  // the runner picks the one compared file by default and treats the label F16 as the float file
  for (const [id, e] of Object.entries(big)) {
    assert.deepStrictEqual(R.variantLabels("", e), e.default_variants, id);
    const f = e.files[e.default_variants[0]];
    assert.ok(R.pinnedUrl(f).includes(`/resolve/${f.revision}/`) && !R.pinnedUrl(f).includes("/resolve/main/"), id);
  }
});

test("compare-llama-big.yml: manual only, read-only, no secret, no cache, no artifact, pinned actions, time limits, Linux runners only", () => {
  const p = path.join(root, ".github", "workflows", "compare-llama-big.yml");
  if (!fs.existsSync(p)) return; // a checkout without workflows
  const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
  const code = t.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  const problems = (c) => {
    const bad = [];
    if (!/\non:\n  workflow_dispatch:\n/.test(c) || /\n  (push|pull_request|pull_request_target|schedule|workflow_run):/.test(c)) bad.push("not manual only");
    if (!/\npermissions:\n  contents: read\n/.test(c) || /: write/.test(c)) bad.push("permissions");
    if (/secrets\.|GITHUB_TOKEN|GH_TOKEN|github\.token/.test(c)) bad.push("a secret");
    if (/actions\/cache|upload-artifact|download-artifact/.test(c)) bad.push("cache or artifact");
    if ((c.match(/if: github\.event\.repository\.private == false/g) || []).length !== 2) bad.push("runs in the private repository");
    if ((c.match(/persist-credentials: false/g) || []).length !== 2) bad.push("the token stays in the checkout");
    const uses = [...c.matchAll(/uses: (\S+)/g)].map((m) => m[1]);
    if (uses.length !== 2 || !uses.every((u) => /^actions\/checkout@[0-9a-f]{40}$/.test(u))) bad.push("an action that is not the pinned checkout");
    if (/pip |pip3 |apt-get|brew |npm |npx |curl |wget |docker /.test(c)) bad.push("something is installed or downloaded by the workflow itself");
    if (/run:.*\$\{\{/.test(c) || c.split("\n").some((l) => /^\s{10}(?!\S+: )\S.*\$\{\{/.test(l))) bad.push("an input inside a command");
    if (/llama-connect|llama-bench|llama-quantize/.test(c)) bad.push("another binary of the package is named");
    if (/macos|windows/i.test(c)) bad.push("a runner that is not Linux");
    for (const s of c.split("\n      - ").slice(1)) if (/cargo (build|test)|ci-compare-run\.js run|rm -rf \/usr/.test(s) && !/timeout-minutes: /.test(s)) bad.push("a heavy step without a time limit: " + s.slice(0, 50));
    if (!/timeout-minutes: \$\{\{ matrix\.job_limit \}\}/.test(c) || !/timeout-minutes: \$\{\{ matrix\.limit \}\}/.test(c)) bad.push("the limits of the entry are not used");
    if (!/ci-compare-run\.js run --model "\$MODEL" --float "\$FL" --no-speed /.test(c)) bad.push("the run line");
    if (!/node tools\/ci-big\.js check\n\s+node tools\/ci-big\.js plan --models "\$MODELS" --float "\$FLOAT" --stretch "\$STRETCH" --oses "\$OSES"/.test(c)) bad.push("the plan does not check the manifest first");
    if (!/BURITI_CI_REQUIRED: build,compare/.test(c)) bad.push("the gate");
    for (const f of c.match(/tools\/[A-Za-z0-9._-]+\.(?:json|js|txt)\b/g) || []) if (!fs.existsSync(path.join(root, f))) bad.push("missing file " + f);
    return bad;
  };
  assert.deepStrictEqual(problems(code), []);
  // the word in the whole text too: tools/ci-workflows.test.js lists every workflow that names an Apple runner
  assert.ok(!/macos-/.test(t));
  // the check has teeth
  for (const [a, b] of [["contents: read", "contents: write"], ["  workflow_dispatch:", "  push:"], ["persist-credentials: false", "persist-credentials: true"], ["timeout-minutes: ${{ matrix.limit }}", "x: 1"], [" --no-speed", ""], ["node tools/ci-big.js check\n          node tools/ci-big.js plan", "node tools/ci-big.js plan"], ["# v7.0.1", "\n      - uses: other/action@v1"], ['--model "$MODEL"', '--model "${{ matrix.model }}"']]) {
    assert.ok(code.includes(a) || t.includes(a), a);
    assert.ok(problems(code.split(a).join(b)).length > 0, "accepted without: " + a);
  }
  // the inputs the description promises exist
  for (const n of ["entries", "float", "stretch", "run_x86", "run_arm", "no_repack", "free_disk"]) assert.match(t, new RegExp(`\\n {6}${n}:\\n {8}description: "`), n);
});
