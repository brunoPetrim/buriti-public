// Section `firstrun` of the CI report (D162): reads <out>/firstrun.json written by tools/firstrun-validate.js (workflow
// validate-firstrun.yml): profile and first-run facts, the port rules, and the soak (RSS numbers, swaps, idle unload).
// Only reads a file. Hooked into tools/ci-report.js with two lines.
"use strict";
const fs = require("fs");
const path = require("path");
const { digestSection } = require("./ci-network.js");

const cut = (s, n) => { const t = String(s == null ? "" : s); return t.length > n ? t.slice(0, n - 3) + "..." : t; };
const readOpt = (dir, name) => { try { return fs.readFileSync(path.join(dir, name), "utf8"); } catch (_) { return null; } };

const NOTE = "Only the manual validate-firstrun workflow fills this: the RELEASE executable on 127.0.0.1 with temporary folders and a throw-away user home. The soak downloads three tiny catalog models through the program's own route (SHA-256 checked by the program). RSS and timings are one run on a shared runner: NOISE, NOT a memory or speed claim, and 'no steady growth' is not proof of no leak. Tokens, the API key and paths are redacted.";

const NOT_COVERED = [
  "Only the tiny catalog models (about 0.4 to 0.8 GB) and answers of at most 12 tokens: a big model, a long context, vision, audio and the llama.cpp engine are not in the soak (llama.cpp is never downloaded in this workflow).",
  "300 requests are a short soak: a leak of a few KB per request is below what RSS on a shared runner can show; hours of use, many conversations and the history growing are not covered.",
  "The Windows profile (APPDATA) and its ACLs were not exercised on the runners (only Linux and macOS); Unix modes are read as the code sets them, no other user account was tried, and the macOS Keychain is not used by the program.",
  "Two instances were started on one data folder to see the ports and tokens; simultaneous writes to the same history folder were NOT tested (since 0.5.0 the code takes a file lock and writes atomically, D186, but only unit tests with threads cover it; no second process wrote at the same time).",
  "A GUI, a browser, the page itself (see validate-browsers) and a real first-run click path are not part of this workflow.",
];

function readFirstrun(dir, phases = {}) {
  const text = readOpt(dir, "firstrun.json");
  const ph = phases.firstrun_validate ? { status: phases.firstrun_validate.exit_code === 0 ? "ok" : "failed", exit_code: phases.firstrun_validate.exit_code, seconds: phases.firstrun_validate.seconds } : { status: "not run" };
  const out = { status: text != null ? "measured" : phases.firstrun_validate || phases.build_release ? "no result file" : "not run", note: NOTE, phase: ph, not_covered: NOT_COVERED };
  if (text == null) return out;
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ...out, status: "unreadable" }; }
  if (!j || j.schema !== "buriti-firstrun/1") return { ...out, status: "unreadable (schema " + cut(j && j.schema, 40) + ")" };
  out.platform = j.platform; out.arch = j.arch; out.node = j.node; out.binary = j.binary || null; out.summary = j.summary || null;
  out.sections = Object.entries(j.sections || {}).map(([k, v]) => digestSection(k, v));
  out.findings = out.sections.flatMap((s) => s.steps.filter((x) => x.result === "FAIL").map((x) => ({ section: s.name, step: x.name, detail: x.detail })));
  const soak = j.sections && j.sections.soak && j.sections.soak.facts ? j.sections.soak.facts : {};
  out.soak = {
    models: soak.models || [], requests: soak.requests || null, engine_ready_seconds_noisy: soak.engine_ready_seconds_noisy,
    rss_samples: Array.isArray(soak.rss_samples) ? soak.rss_samples.slice(0, 40) : [], rss_judgement: soak.rss_judgement || null,
    swaps: Array.isArray(soak.swaps) ? soak.swaps.slice(0, 12) : [], idle: soak.idle || null,
  };
  out.notes = (j.notes || []).slice(0, 10).map((n) => cut(n, 300));
  return out;
}

// the smaps_rollup split (Linux only): a number, "n/a" when the platform cannot give it (recorded as null), empty when the report has none
const smapsCell = (v) => (v === null ? "n/a" : v ?? "");

function renderMd(L, f) {
  if (!f || f.status === "not run") return;
  L.push("## First run, profile and soak of the release program (validate-firstrun; RSS and timings are NOISE)");
  L.push("- phase: " + f.phase.status + (f.phase.seconds !== undefined ? ", " + f.phase.seconds + " s" : "") + "; " + (f.status === "measured" ? `${f.platform}/${f.arch}, node ${f.node}` : f.status));
  if (f.status === "measured") {
    if (f.summary) L.push("- steps: " + f.summary.passed + " passed, " + f.summary.failed + " FAILED, " + f.summary.skipped + " skipped or not run");
    for (const s of f.sections) {
      L.push("");
      L.push(`### ${s.name}: ${s.what} (${s.passed} pass, ${s.failed} FAIL, ${s.skipped} skipped)`);
      for (const x of s.steps) L.push(`- ${x.result}: ${x.name}${x.detail ? " -- " + x.detail : ""}`);
      const facts = { ...s.facts };
      delete facts.rss_samples; delete facts.swaps; delete facts.rss_judgement;
      if (Object.keys(facts).length) L.push("- facts: " + cut(JSON.stringify(facts), 900));
    }
    const sk = f.soak;
    if (sk.rss_samples.length) {
      L.push("");
      L.push("### Soak: RSS (MiB) of the program");
      L.push("| point | requests | RSS MiB | anon or private MiB | file MiB | smaps Pss anon MiB | smaps Pss file MiB |");
      L.push("|---|---|---|---|---|---|---|");
      for (const r of sk.rss_samples) L.push(`| ${r.label} | ${r.requests} | ${r.rss_mib === null ? "?" : r.rss_mib} | ${r.anon_mib ?? r.private_mib ?? ""} | ${r.file_mib ?? ""} | ${smapsCell(r.smaps_anon_mib)} | ${smapsCell(r.smaps_file_mib)} |`);
      const j = sk.rss_judgement;
      if (j) {
        L.push("");
        L.push(`Slope: ${j.slope_mib_per_100_requests} MiB per 100 requests (all samples), ${j.slope_after_warmup_mib_per_100_requests === null ? "n/a (fewer than 3 samples after the first 100 requests)" : j.slope_after_warmup_mib_per_100_requests + " after the first 100"}. ${j.verdict}.`);
        if (j.label) L.push("_" + j.label + "_");
      }
    }
    if (sk.swaps.length) {
      L.push("");
      L.push("### Soak: swaps by name through /v1");
      L.push("| model | HTTP | seconds (noisy) | RSS MiB | anon or private MiB | file MiB |");
      L.push("|---|---|---|---|---|---|");
      for (const s of sk.swaps) L.push(`| ${s.model} | ${s.status} | ${s.seconds_noisy} | ${s.rss_mib === null ? "?" : s.rss_mib} | ${s.anon_mib ?? s.private_mib ?? ""} | ${s.file_mib ?? ""} |`);
    }
    if (sk.idle) L.push("\nIdle unload: " + JSON.stringify(sk.idle));
    if (f.findings.length) {
      L.push("");
      L.push("**Failed steps (a difference between the documented behaviour and what the program did, or a lab problem; read the detail):**");
      for (const x of f.findings) L.push(`- ${x.section}: ${x.step} -- ${x.detail || ""}`);
    }
    for (const x of f.notes) L.push("- note: " + x);
  }
  L.push("");
  L.push("Not covered by this workflow:");
  for (const x of f.not_covered) L.push("- " + x);
  L.push("");
}

module.exports = { readFirstrun, renderMd, NOT_COVERED };
