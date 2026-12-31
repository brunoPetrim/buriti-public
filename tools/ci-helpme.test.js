// Tests of tools/ci-helpme.js (no network beyond a fake Help-us server on 127.0.0.1, no program, no model).
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const http = require("http");
const fs = require("fs");
const path = require("path");
const H = require("./ci-helpme.js");

// ------------------------------------------------------------------ a fake Help-us server (the routes of src/helpme/mod.rs)
function fakeServer({ states, report, startStatus = 200, stopEndsJob = true, token = "tok-0123456789abcdef" }) {
  const seen = { start: [], stop: 0, status: 0, badToken: 0 };
  let i = 0, stopped = false;
  const srv = http.createServer((req, res) => {
    if (req.headers["x-buriti-token"] !== token) { seen.badToken++; res.writeHead(401); res.end("no"); return; }
    const url = new URL(req.url, "http://x");
    const send = (code, body, type = "application/json") => { res.writeHead(code, { "content-type": type }); res.end(typeof body === "string" ? body : JSON.stringify(body)); };
    if (req.method === "GET" && url.pathname === "/api/helpme/plan") return send(200, { models: [] });
    if (req.method === "POST" && url.pathname === "/api/helpme/start") {
      let b = ""; req.on("data", (d) => (b += d)); req.on("end", () => { seen.start.push(JSON.parse(b)); startStatus === 200 ? send(200, { job_id: "j1" }) : send(startStatus, { code: "err_hm_bad_model", args: ["x"], en: "Unknown model: x." }); });
      return;
    }
    if (req.method === "GET" && url.pathname === "/api/helpme/status") {
      seen.status++;
      const st = stopped && stopEndsJob ? { state: "stopped", step: { id: "", title: "" }, done: 1, total: 5, models: [], elapsed_s: 9 } : states[Math.min(i++, states.length - 1)];
      return send(200, st);
    }
    if (req.method === "POST" && url.pathname === "/api/helpme/stop") { seen.stop++; stopped = true; return send(200, { state: "stopping" }); }
    if (req.method === "GET" && url.pathname === "/api/helpme/report") {
      return url.searchParams.get("format") === "json" ? send(200, report) : send(200, "=== BURITI-HELPME-REPORT v1 BEGIN ===\nline\n=== BURITI-HELPME-REPORT v1 END ===\n", "text/plain");
    }
    send(404, "none");
  });
  return new Promise((r) => srv.listen(0, "127.0.0.1", () => r({ srv, seen, base: "http://127.0.0.1:" + srv.address().port, token })));
}
const running = (done, step = "models") => ({ state: "running", step: { id: step, title: step }, done, total: 5, models: [{ name: "m.gguf", state: "running", verdict: "" }], elapsed_s: done });

const SAMPLE = {
  schema: "buriti-helpme-report/1", partial: false, header: ["h"], final_state: "done",
  sections: [
    { id: "machine", title: "1. Machine", status: "PASS", lines: ["CPU: Fake CPU", "CPU extensions: neon dotprod", "Kernel path in use: NEON", "NEON mode: dotprod (kernels sdot)", "Repacked kernels: Q4_K Q6_K", "NEON attention: ON (checked)", "Switches set: none", "RAM: 7000 MB total, 5000 MB available now"], items: [] },
    {
      id: "models", title: "2. Models", status: "FINDING", lines: ["qwen3-0.6b.gguf: file 400 MB, memory check: fits"], items: [
        { status: "PASS", name: "loads", detail: "", model: "m1.gguf" },
        { status: "FINDING", name: "golden comparison", detail: "diverges late (golden recorded on windows on 2026-12-01 with the same file)", model: "m1.gguf" },
        { status: "FINDING", name: "variants summary", detail: "the answers equal the golden when: BURITI_NEON_ATTN=0. That switch is the place to look.", model: "m1.gguf" },
        { status: "PASS", name: "variant 'x'", detail: "same", model: "m1.gguf" },
        { status: "PASS", name: "golden comparison", detail: "same (golden recorded on windows on 2026-12-01 with the same file)", model: "m2.gguf" },
      ],
    },
    { id: "gpu", title: "4. GPU", status: "SKIPPED", lines: [], items: [{ status: "SKIPPED", name: "no GPU", detail: "none", model: null }] },
  ],
  counts: { pass: 3, fail: 0, finding: 2, skipped: 1 }, notes: ["a note"], not_covered: [],
};

// ------------------------------------------------------------------ pure functions
test("splitList and validateModels refuse unknown and malformed ids", () => {
  assert.deepStrictEqual(H.splitList("a, b  c,none"), ["a", "b", "c"]);
  assert.deepStrictEqual(H.splitList(""), []);
  const known = ["qwen3-0.6b", "llama3.2-1b"];
  assert.deepStrictEqual(H.validateModels(["qwen3-0.6b", "qwen3-0.6b"], known), { ids: ["qwen3-0.6b"], errors: [] });
  assert.match(H.validateModels(["nope"], known).errors[0], /unknown catalog model id: nope/);
  assert.match(H.validateModels(["../etc/passwd"], known).errors[0], /not a catalog id/);
  assert.match(H.validateModels(["Qwen3; rm -rf"], known).errors[0], /not a catalog id/);
  assert.match(H.validateModels([], known).errors[0], /no model chosen/);
  assert.ok(H.validateModels(Array.from({ length: 9 }, (_, i) => "m" + i), null).errors.some((e) => /at most 8/.test(e)));
});

test("catalogIds reads the ids of src/catalog/data.json and qwen3-0.6b is among them", () => {
  const src = fs.readFileSync(path.join(__dirname, "..", "src", "catalog", "data.json"), "utf8");
  const ids = H.catalogIds(src);
  assert.ok(ids.length > 10 && ids.includes("qwen3-0.6b"), "ids: " + ids.length);
});

test("buildStartBody has exactly the fields of StartBody and puts the models in download", () => {
  const b = H.buildStartBody({ models: ["qwen3-0.6b"], llama: true, gpu: false, clip: true, mlxDownload: ["x-mlx"] });
  assert.deepStrictEqual(Object.keys(b).sort(), ["add", "checks", "clip", "download", "gpu", "images", "llama", "mlx", "mlx_download", "models", "speed", "videos"]);
  assert.strictEqual(b.speed, false, "off unless asked");
  assert.strictEqual(H.buildStartBody({ models: [], speed: true }).speed, true);
  assert.deepStrictEqual([b.checks, H.buildStartBody({ models: [], checks: true }).checks], [false, true]);
  assert.deepStrictEqual(b.download, ["qwen3-0.6b"]);
  assert.deepStrictEqual(b.models, []);
  assert.strictEqual(b.llama, true); assert.strictEqual(b.gpu, false); assert.strictEqual(b.clip, true);
  assert.deepStrictEqual(b.mlx_download, ["x-mlx"]);
  assert.deepStrictEqual([b.add, H.buildStartBody({ models: [], add: ["voice:v"] }).add], [[], ["voice:v"]]);
  assert.deepStrictEqual(H.validateAdd(["voice:kokoro-82m-zh", "whisper:base", "whisper:base"]), { add: ["voice:kokoro-82m-zh", "whisper:base"], errors: [] });
  for (const bad of ["gguf:x", "voice:", "voice:../x", "kokoro-82m-zh"]) assert.strictEqual(H.validateAdd([bad]).errors.length, 1, bad);
  assert.strictEqual(H.bool("TRUE"), true); assert.strictEqual(H.bool("false"), false); assert.strictEqual(H.bool(""), false);
});

test("summarizeReport keeps the machine lines and ALL items of Models, with one summary per model", () => {
  const s = H.summarizeReport(SAMPLE);
  assert.strictEqual(s.machine_lines.length, SAMPLE.sections[0].lines.length);
  assert.ok(s.machine_lines.some((l) => /NEON mode/.test(l)) && s.machine_lines.some((l) => /NEON attention/.test(l)) && s.machine_lines.some((l) => /Repacked/.test(l)) && s.machine_lines.some((l) => /Switches set/.test(l)));
  assert.strictEqual(s.models_items.length, 5, "no item may be cut");
  assert.deepStrictEqual(s.models_items.map((i) => i.name), SAMPLE.sections[1].items.map((i) => i.name));
  assert.strictEqual(s.per_model.length, 2);
  const m1 = s.per_model[0], m2 = s.per_model[1];
  assert.strictEqual(m1.model, "m1.gguf");
  assert.strictEqual(m1.verdict, "diverges late");
  assert.match(m1.variants_summary.text, /BURITI_NEON_ATTN=0/);
  assert.strictEqual(m1.status, "FINDING");
  assert.strictEqual(m2.verdict, "same");
  assert.strictEqual(m2.variants_summary, null);
  assert.deepStrictEqual(s.counts, SAMPLE.counts);
  assert.ok(s.other_sections.some((x) => x.id === "gpu"));
});

test("the section of the fastest settings is kept uncut, lines and items", () => {
  const lines = Array.from({ length: 60 }, (_, i) => "line " + i);
  const s = H.summarizeReport({ sections: [{ id: "speed", title: "5b. Fastest settings of this computer", status: "FINDING", lines, items: [{ status: "PASS", name: "default (nothing changed)", detail: "the reference" }] }] });
  assert.deepStrictEqual(s.other_sections.map((x) => [x.id, x.lines.length, x.items.length]), [["speed", 60, 1]]);
});

test("summarizeReport survives an empty or odd report", () => {
  const s = H.summarizeReport({});
  assert.deepStrictEqual(s.models_items, []);
  assert.deepStrictEqual(s.per_model, []);
  assert.strictEqual(H.summarizeReport(null).counts, null);
});

test("redaction removes the token, the key, folders, e-mails and home paths, but not ordinary words", () => {
  const r = H.makeRedact(["tok-0123456789abcdef", "buriti-" + "a".repeat(64), "/tmp/buriti-hu-home-xyz"], "runner");
  const t = r("token tok-0123456789abcdef key buriti-" + "a".repeat(64) + " dir /tmp/buriti-hu-home-xyz/x file /home/" + "someuser/.cache mail a.b@example.com X-Buriti-Token: abcdef123456 on the runner");
  assert.ok(!/tok-0123456789abcdef|aaaaaaaaaa|hu-home-xyz|someuser|example\.com|abcdef123456/.test(t), t);
  assert.ok(/the runner$/.test(t), "ordinary words stay: " + t);
  assert.deepStrictEqual(H.mapStrings({ a: ["tok-0123456789abcdef", 3], b: { c: "x" } }, r), { a: ["<redacted>", 3], b: { c: "x" } });
});

test("progressLine shows the step, the counters and the models", () => {
  const l = H.progressLine(running(2, "models"));
  assert.match(l, /state=running step=models/); assert.match(l, /2\/5/); assert.match(l, /m\.gguf=running/);
});

// ------------------------------------------------------------------ polling against the fake server
test("pollJob follows the job until done and prints progress lines", async () => {
  const f = await fakeServer({ states: [running(0), running(1), running(1), { ...running(5), state: "done" }], report: SAMPLE });
  try {
    const c = H.makeClient(f.base, f.token);
    const lines = [];
    const r = await H.pollJob(c, { timeoutMs: 10000, pollMs: 5, log: (l) => lines.push(l) });
    assert.strictEqual(r.state, "done"); assert.strictEqual(r.timed_out, false); assert.strictEqual(r.polls, 4);
    assert.ok(lines.length >= 3 && lines.every((l) => /\[helpme\]/.test(l)), JSON.stringify(lines));
    assert.strictEqual(f.seen.stop, 0); assert.strictEqual(f.seen.badToken, 0);
    const rep = await c.json("GET", "/api/helpme/report?format=json");
    assert.strictEqual(rep.status, 200); assert.strictEqual(rep.j.schema, "buriti-helpme-report/1");
    const txt = await c.json("GET", "/api/helpme/report?format=txt");
    assert.match(txt.text, /BURITI-HELPME-REPORT v1 BEGIN/);
  } finally { f.srv.close(); }
});

test("pollJob times out, asks for a stop and returns the stopped state", async () => {
  const f = await fakeServer({ states: [running(1)], report: SAMPLE });
  try {
    const c = H.makeClient(f.base, f.token);
    const lines = [];
    const r = await H.pollJob(c, { timeoutMs: 60, pollMs: 10, stopWaitMs: 5000, log: (l) => lines.push(l) });
    assert.strictEqual(r.timed_out, true); assert.strictEqual(r.state, "stopped"); assert.strictEqual(f.seen.stop, 1);
    assert.ok(lines.some((l) => /TIMEOUT/.test(l)));
  } finally { f.srv.close(); }
});

test("pollJob gives up when the stop is ignored", async () => {
  const f = await fakeServer({ states: [running(1)], report: SAMPLE, stopEndsJob: false });
  try {
    const r = await H.pollJob(H.makeClient(f.base, f.token), { timeoutMs: 30, pollMs: 5, stopWaitMs: 60, log: () => {} });
    assert.strictEqual(r.timed_out, true); assert.strictEqual(r.state, "running"); assert.match(r.error, /did not end/);
  } finally { f.srv.close(); }
});

test("pollJob reports an unreachable server instead of waiting for the timeout", async () => {
  const f = await fakeServer({ states: [running(1)], report: SAMPLE });
  const c = H.makeClient(f.base, "wrong-token-value");
  try {
    const r = await H.pollJob(c, { timeoutMs: 60000, pollMs: 1, log: () => {} });
    assert.strictEqual(r.state, "unreachable"); assert.ok(f.seen.badToken >= 20);
  } finally { f.srv.close(); }
});

test("a refused start (unknown model) is visible to the driver as an HTTP 400 with the coded error", async () => {
  const f = await fakeServer({ states: [running(1)], report: SAMPLE, startStatus: 400 });
  try {
    const c = H.makeClient(f.base, f.token);
    const r = await c.json("POST", "/api/helpme/start", H.buildStartBody({ models: ["x"] }));
    assert.strictEqual(r.status, 400); assert.strictEqual(r.j.code, "err_hm_bad_model");
    assert.deepStrictEqual(f.seen.start[0].download, ["x"]);
  } finally { f.srv.close(); }
});

// The macOS job of 0.9.9: the program answered "Unknown model: nemotron-3-nano-4b." to the start, nothing ran and the job stayed green.
test("a refused start or a battery that ran nothing fails the job with the message", () => {
  const start = "POST /api/helpme/start (download of the chosen small models by the program, SHA-256 checked there)";
  const refused = { schema: H.SCHEMA, steps: [{ name: "GET /api/helpme/plan answers", ok: true, detail: "HTTP 200" }, { name: start, ok: false, detail: "HTTP 400: Unknown model: nemotron-3-nano-4b." }], job: null, summary: null };
  assert.strictEqual(H.fatalOf(refused), "the battery refused to start: HTTP 400: Unknown model: nemotron-3-nano-4b.");
  const g = H.gateOf(JSON.stringify(refused));
  assert.strictEqual(g.ok, false); assert.match(g.message, /refused to start: HTTP 400: Unknown model: nemotron-3-nano-4b\./);
  // the message the driver wrote itself wins
  assert.deepStrictEqual(H.gateOf(JSON.stringify({ ...refused, fatal: "the battery refused to start: x" })), { ok: false, message: "the battery refused to start: x" });
  // a battery that started and ended without a single step
  const ok = (over) => ({ schema: H.SCHEMA, steps: [{ name: start, ok: true, detail: "job started" }], job: { state: "done", timed_out: false, polls: 3, last: { state: "done", done: 5, total: 5 } }, summary: H.summarizeReport(SAMPLE), ...over });
  assert.strictEqual(H.fatalOf(ok({})), null);
  assert.strictEqual(H.gateOf(JSON.stringify(ok({}))).ok, true);
  assert.match(H.fatalOf(ok({ job: { state: "done", timed_out: false, last: { state: "done", done: 0, total: 0 } } })), /ended \(done\) with zero steps/);
  assert.match(H.fatalOf(ok({ job: { state: "failed", timed_out: false, last: null } })), /ended \(failed\) with zero steps/);
  assert.match(H.fatalOf(ok({ summary: H.summarizeReport({ ...SAMPLE, counts: { pass: 0, fail: 0, finding: 0, skipped: 0 } }) })), /report has zero items/);
  // what stays a finding of the report, as before: failed items, a step of the battery that failed, a timeout, a program that never started
  assert.strictEqual(H.fatalOf(ok({ summary: H.summarizeReport({ ...SAMPLE, counts: { pass: 0, fail: 4, finding: 0, skipped: 0 } }) })), null);
  assert.strictEqual(H.fatalOf(ok({ job: { state: "stopped", timed_out: true, last: { state: "stopped", done: 2, total: 9 } } })), null);
  assert.strictEqual(H.fatalOf({ schema: H.SCHEMA, steps: [{ name: "driver", ok: false, detail: "the program did not start" }], job: null, summary: null }), null);
  assert.strictEqual(H.fatalOf(null), null); assert.strictEqual(H.fatalOf({}), null);
  // no result file: the build failed and has a gate of its own; a file that does not parse is a failure
  assert.strictEqual(H.gateOf(null).ok, true);
  assert.strictEqual(H.gateOf("{not json").ok, false);
});

test("the gate command of the driver exits 1 with an error notice for a refused start and 0 for a battery that ran", () => {
  const { spawnSync } = require("child_process");
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "helpme-gate-"));
  try {
    const gate = () => spawnSync(process.execPath, [path.join(__dirname, "ci-helpme.js"), "gate", "--out", dir], { encoding: "utf8" });
    assert.strictEqual(gate().status, 0, "no file: not this gate's business");
    const start = { name: "POST /api/helpme/start (download of the chosen small models by the program, SHA-256 checked there)", ok: false, detail: "HTTP 400: Unknown model: nemotron-3-nano-4b." };
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify({ schema: H.SCHEMA, steps: [start], job: null, summary: null }));
    const bad = gate();
    assert.strictEqual(bad.status, 1);
    assert.match(bad.stdout, /^::error title=Help us battery::the battery refused to start: HTTP 400: Unknown model: nemotron-3-nano-4b\.$/m);
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify({ schema: H.SCHEMA, steps: [{ ...start, ok: true }], job: { state: "done", timed_out: false, last: { done: 7, total: 7 } }, summary: H.summarizeReport(SAMPLE) }));
    assert.strictEqual(gate().status, 0);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("the workflow fails the job through that gate, after the report and next to the gate of the build", () => {
  const y = fs.readFileSync(path.join(__dirname, "..", ".github", "workflows", "validate-helpme.yml"), "utf8").replace(/\r\n/g, "\n");
  const at = y.indexOf("node tools/ci-helpme.js gate --out ci-out || rc=1");
  assert.ok(at > y.indexOf("node tools/ci-report.js report"), "after the report step");
  assert.ok(y.slice(at).includes('node tools/ci-report.js gate || rc=1\n          exit "$rc"'));
  // the gate step is not allowed to be forgiven
  assert.doesNotMatch(y.slice(y.lastIndexOf("- name:", at), at), /continue-on-error/);
});

test("a refused start shows in the section of the report, where the notices mark it", () => {
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "helpme-test-"));
  try {
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify({ schema: H.SCHEMA, platform: "darwin", arch: "arm64", node: "v22", steps: [], fatal: "the battery refused to start: HTTP 400: Unknown model: nemotron-3-nano-4b." }));
    const L = []; H.renderMd(L, H.readHelpme(dir, { helpme_run: { exit_code: 1, seconds: 3 } }));
    assert.match(L.join("\n"), /^- \*\*THE JOB FAILED: the battery refused to start: HTTP 400: Unknown model: nemotron-3-nano-4b\.\*\*$/m);
    const n = require("./ci-report.js").noticeLines(L.join("\n"));
    const top = n[0].split("%0A---%0A")[0];
    assert.ok(top.includes("NEEDS ATTENTION (") && top.includes("THE JOB FAILED: the battery refused to start"), n[0]);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("the hardware health section of the battery is kept by the summary and rendered", () => {
  const rep = { ...SAMPLE, sections: [...SAMPLE.sections, { id: "health", title: "1b. Hardware health", status: "FINDING", lines: ["Temperature: 71 C at the start"], items: [{ status: "FINDING", name: "disk", detail: "2 reallocated sectors", model: null }] }] };
  const s = H.summarizeReport(rep);
  assert.deepStrictEqual(s.other_sections.map((x) => x.id), ["health", "gpu"]);
  const L = []; H.renderMd(L, { status: "measured", phase: { status: "ok" }, steps: [], not_covered: [], ...s });
  const md = L.join("\n");
  assert.match(md, /^### 1b\. Hardware health \[FINDING\]\n- Temperature: 71 C at the start\n- FINDING disk: 2 reallocated sectors$/m);
});

// ------------------------------------------------------------------ the section of the CI report
test("readHelpme and renderMd show the machine block, every Models item and the per-model line", () => {
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "helpme-test-"));
  try {
    assert.strictEqual(H.readHelpme(dir, {}).status, "not run");
    const R = { schema: H.SCHEMA, platform: "linux", arch: "arm64", node: "v22", binary: { file: "buriti", bytes: 1 }, options: { models: ["qwen3-0.6b"] },
      machine_at_start: { cpu_model: "Fake CPU", logical_cores: 4, cpu_extensions_node: ["asimd"], ram_total_mb: 7000, ram_free_mb_at_start: 6000, disk_free_mb_at_start: 9000, os: "linux 6", arch: "arm64" },
      steps: [{ name: "start", ok: true }], job: { state: "done", polls: 4, timed_out: false, errors: 0 }, summary: H.summarizeReport(SAMPLE), report_txt: "a\nb\n" };
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify(R));
    const h = H.readHelpme(dir, { helpme_run: { exit_code: 0, seconds: 12 } });
    assert.strictEqual(h.status, "measured"); assert.strictEqual(h.models_items.length, 5); assert.strictEqual(h.machine_lines.length, 8);
    const L = []; H.renderMd(L, h);
    const md = L.join("\n");
    assert.match(md, /Fake CPU/); assert.match(md, /extensions asimd/); assert.match(md, /6000 MB free/); assert.match(md, /disk free 9000 MB/);
    assert.match(md, /NEON mode: dotprod/); assert.match(md, /variants summary/); assert.match(md, /BURITI_NEON_ATTN=0/);
    assert.match(md, /m1\.gguf: verdict diverges late/); assert.match(md, /variant 'x'/);
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify({ ...R, schema: "other" }));
    assert.match(H.readHelpme(dir, {}).status, /unreadable/);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("the console lines of the engine reach the report: self-tests and memory, no timing lines, repeats counted, secrets redacted", () => {
  const vm = "[native] macOS vm: resident 246 MiB, reusable 190 MiB, phys_footprint 41 MiB";
  const log = ["listening on #token=abc", "[native] NEON kernels: dotprod (sdot) tok-secret", vm, vm, "[native] diag: Q5_0: 0.42s", "[native] diag prefill 0.03s: x", "[native] resident after unload: n/a -> n/a"].join("\r\n");
  const lines = H.engineLines(log, (s) => s.replace("tok-secret", "***"));
  assert.deepStrictEqual(lines, ["[native] NEON kernels: dotprod (sdot) ***", vm + " (2 times)", "[native] resident after unload: n/a -> n/a"]);
  const dir = fs.mkdtempSync(path.join(require("os").tmpdir(), "helpme-test-"));
  try {
    fs.writeFileSync(path.join(dir, "helpme.json"), JSON.stringify({ schema: H.SCHEMA, steps: [], engine_lines: lines }));
    const L = []; H.renderMd(L, H.readHelpme(dir, { helpme_run: { exit_code: 0, seconds: 1 } }));
    assert.match(L.join("\n"), /phys_footprint 41 MiB \(2 times\)/);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("the workflow is manual, read-only, without secrets, cache or artifact upload", () => {
  const y = fs.readFileSync(path.join(__dirname, "..", ".github", "workflows", "validate-helpme.yml"), "utf8");
  assert.match(y, /workflow_dispatch:/); assert.doesNotMatch(y, /^\s*(push|pull_request):/m);
  assert.match(y, /permissions:\s*\n\s*contents: read/);
  assert.doesNotMatch(y, /secrets\./); assert.doesNotMatch(y, /actions\/cache|upload-artifact/);
  for (const m of y.matchAll(/uses:\s*(\S+)/g)) assert.match(m[1], /^actions\/[a-z-]+@[0-9a-f]{40}$/, m[1]);
  assert.match(y, /node tools\/ci-report\.js run helpme_run/);
});
