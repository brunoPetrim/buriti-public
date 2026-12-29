// node --test tools/ci-network.test.js  (D162): the `network` and `firstrun` sections of the CI report, through the real buildReport of tools/ci-report.js.
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const N = require("./ci-network.js");
const F = require("./ci-firstrun.js");
const R = require("./ci-report.js");

const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "ci-net-test-"));
const step = (name, ok, detail) => ({ name, ok, ms: 5, detail });
const netFile = () => ({
  schema: "buriti-network/1", platform: "linux", arch: "x64", node: "v22", openssl: "OpenSSL 3.0.13", binary: { file: "buriti", bytes: 1 },
  summary: { passed: 3, failed: 1, skipped: 1 },
  sections: {
    proxy: { what: "proxy", steps: [step("through the proxy", true, "2 requests"), step("NO_PROXY bypass", true)], facts: { through_proxy: { requests: 2 } } },
    classify: { what: "kinds", steps: [step("closed proxy port", false, "observed err_dl_blocked, expected err_dl_proxy"), step("stall", null, "skipped: --skip-stall")], facts: {}, rows: [{ case: "proxy-closed-port", via: "proxy setting", expected: "err_dl_proxy", observed: "err_dl_blocked" }, { case: "cut", via: "server", expected: "err_dl_blocked", observed: "err_dl_blocked" }] },
    tls: { what: "tls", steps: [step("refused without the CA", true)], facts: {} },
  },
  notes: ["note"],
});
const frFile = () => ({
  schema: "buriti-firstrun/1", platform: "darwin", arch: "arm64", node: "v22", summary: { passed: 2, failed: 0, skipped: 0 },
  sections: {
    profile: { what: "profile", steps: [step("keys are in the profile", true)], facts: { profile_folder_mode: "755" } },
    soak: { what: "soak", steps: [step("300 requests", true)], facts: { models: [{ id: "a" }], requests: { planned: 300, ok: 300, failed: 0 }, rss_samples: [{ label: "start", requests: 0, rss_mib: 500 }, { label: "end", requests: 300, rss_mib: 520 }], rss_judgement: { slope_mib_per_100_requests: 6.7, slope_after_warmup_mib_per_100_requests: 1, verdict: "no steady growth seen", label: "noise" }, swaps: [{ model: "a", status: 200, seconds_noisy: 3, rss_mib: 600 }], idle: { slept_after_seconds_noisy: 70 } } },
  },
  notes: [],
});

test("not run: no file and no phase gives status 'not run' and renders nothing", () => {
  const d = tmp();
  assert.strictEqual(N.readNetwork(d, {}).status, "not run");
  assert.strictEqual(F.readFirstrun(d, {}).status, "not run");
  const L = []; N.renderMd(L, N.readNetwork(d, {})); F.renderMd(L, F.readFirstrun(d, {}));
  assert.deepStrictEqual(L, []);
});

test("a phase without a result file says so", () => {
  const d = tmp();
  assert.strictEqual(N.readNetwork(d, { net_validate: { exit_code: 1, seconds: 3 } }).status, "no result file");
  assert.strictEqual(F.readFirstrun(d, { build_release: { exit_code: 0, seconds: 1 } }).status, "no result file");
});

test("network digest: counts, findings, the classification table", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "network.json"), JSON.stringify(netFile()));
  const n = N.readNetwork(d, { net_validate: { exit_code: 1, seconds: 100 } });
  assert.strictEqual(n.status, "measured");
  assert.deepStrictEqual(n.sections.map((s) => [s.name, s.passed, s.failed, s.skipped]), [["proxy", 2, 0, 0], ["classify", 0, 1, 1], ["tls", 1, 0, 0]]);
  assert.strictEqual(n.findings.length, 1);
  assert.match(n.findings[0].detail, /expected err_dl_proxy/);
  assert.strictEqual(n.classification.length, 2);
  const L = []; N.renderMd(L, n);
  const md = L.join("\n");
  assert.match(md, /### classify/);
  assert.match(md, /proxy-closed-port \| proxy setting \| err_dl_proxy \| err_dl_blocked \*\*DIFFERENT\*\*/);
  assert.match(md, /Failed steps/);
  assert.match(md, /Not covered by this workflow/);
  assert.match(md, /NOT a speed claim/);
});

test("firstrun digest: soak table, slope line, the label that RSS is noise", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "firstrun.json"), JSON.stringify(frFile()));
  const f = F.readFirstrun(d, { firstrun_validate: { exit_code: 0, seconds: 900 } });
  assert.strictEqual(f.status, "measured");
  assert.strictEqual(f.soak.rss_samples.length, 2);
  const L = []; F.renderMd(L, f);
  const md = L.join("\n");
  assert.match(md, /\| end \| 300 \| 520 \|/);
  assert.match(md, /Slope: 6\.7 MiB per 100 requests/);
  assert.match(md, /NOISE/);
  assert.match(md, /swaps by name/);
  assert.ok(!/Failed steps/.test(md));
});

test("a wrong schema or broken JSON is 'unreadable', never a crash", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "network.json"), "{ broken");
  assert.match(N.readNetwork(d, {}).status, /unreadable/);
  fs.writeFileSync(path.join(d, "network.json"), JSON.stringify({ schema: "other/1" }));
  assert.match(N.readNetwork(d, {}).status, /unreadable/);
  fs.writeFileSync(path.join(d, "firstrun.json"), JSON.stringify({ schema: "buriti-network/1" }));
  assert.match(F.readFirstrun(d, {}).status, /unreadable/);
});

test("bounded: a huge detail and 500 steps are cut", () => {
  const j = netFile();
  j.sections.proxy.steps = Array.from({ length: 500 }, (_, i) => step("s" + i, true, "x".repeat(5000)));
  const d = tmp();
  fs.writeFileSync(path.join(d, "network.json"), JSON.stringify(j));
  const n = N.readNetwork(d, {});
  assert.ok(n.sections[0].steps.length <= 80);
  assert.ok(n.sections[0].steps.every((s) => s.detail.length <= 320));
});

test("the single block: buildReport carries both sections, renderBlock puts them inside the checksummed block and verifyBlock accepts it", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "network.json"), JSON.stringify(netFile()));
  fs.writeFileSync(path.join(d, "firstrun.json"), JSON.stringify(frFile()));
  fs.writeFileSync(path.join(d, "phases.tsv"), "build_release\t0\t100\nnet_validate\t1\t200\nfirstrun_validate\t0\t300\n");
  const rep = R.buildReport(d, {});
  assert.strictEqual(rep.network.status, "measured");
  assert.strictEqual(rep.firstrun.status, "measured");
  assert.strictEqual(rep.network.phase.status, "failed");
  const { body, block } = R.renderBlock(rep);
  assert.ok(body.includes('"network"') && body.includes('"firstrun"'));
  assert.match(block, /Network paths of the release program/);
  assert.match(block, /First run, profile and soak/);
  assert.strictEqual(R.verifyBlock(block).ok, true);
  // a truncated paste is still detected
  assert.strictEqual(R.verifyBlock(block.split("\n").slice(0, -3).join("\n")).ok, false);
});

test("without the files the report still has both sections as 'not run' (the other workflows are unchanged)", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "phases.tsv"), "build\t0\t1\ntest\t0\t1\n");
  const rep = R.buildReport(d, {});
  assert.strictEqual(rep.network.status, "not run");
  assert.strictEqual(rep.firstrun.status, "not run");
});

test("firstrun digest: the smaps anon/file split is printed, n/a where the platform has none", () => {
  const d = tmp();
  const j = frFile();
  j.sections.soak.facts.rss_samples = [
    { label: "start", requests: 0, rss_mib: 500, anon_mib: 300, file_mib: 200, smaps_rss_mib: 500, smaps_anon_mib: 301.5, smaps_file_mib: 180.2 },
    { label: "mac", requests: 5, rss_mib: 600, anon_mib: null, file_mib: null, smaps_rss_mib: null, smaps_anon_mib: null, smaps_file_mib: null },
    { label: "old", requests: 9, rss_mib: 610 },
  ];
  fs.writeFileSync(path.join(d, "firstrun.json"), JSON.stringify(j));
  const L = []; F.renderMd(L, F.readFirstrun(d, { firstrun_validate: { exit_code: 0, seconds: 1 } }));
  const md = L.join("\n");
  assert.match(md, /smaps Pss anon MiB \| smaps Pss file MiB/);
  assert.match(md, /\| start \| 0 \| 500 \| 300 \| 200 \| 301\.5 \| 180\.2 \|/);
  assert.match(md, /\| mac \| 5 \| 600 \|  \|  \| n\/a \| n\/a \|/);
  assert.match(md, /\| old \| 9 \| 610 \|  \|  \|  \|  \|/);
});
