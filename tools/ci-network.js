// Section `network` of the CI report (D162): reads <out>/network.json written by tools/net-validate.js (workflow validate-network.yml)
// and turns it into a bounded, redacted digest plus markdown. No network, no execution: it only reads a file.
// Hooked into tools/ci-report.js with two lines (buildReport and renderMd); everything else lives here.
"use strict";
const fs = require("fs");
const path = require("path");

const cut = (s, n) => { const t = String(s == null ? "" : s); return t.length > n ? t.slice(0, n - 3) + "..." : t; };
const readOpt = (dir, name) => { try { return fs.readFileSync(path.join(dir, name), "utf8"); } catch (_) { return null; } };

const NOTE = "Only the manual validate-network workflow fills this: the RELEASE executable on 127.0.0.1 with temporary folders, pointed at OUR OWN node servers (a fake Hugging Face, a proxy, a TLS server with a throw-away private CA made by the preinstalled openssl). The real Hugging Face is used for ONE step (a 3-shard 24 MB model, SHA-256 checked by the program). Tokens, the proxy password and paths are redacted. Timings are one run on a shared runner: NOT a speed claim.";

const NOT_COVERED = [
  "A real company proxy, a TLS-inspecting network, a real firewall: the proxy and the CA here are ours, on loopback. The OS certificate store (feature system-certs) and the OS proxy settings are not read by the program and not exercised here.",
  "A proxy reached over https:// (only http:// proxies were used), SOCKS (not compiled in), IPv6, proxy auth schemes other than Basic.",
  "The real Hugging Face CDN redirects (cas-bridge.xethub.hf.co and the like) beyond the one small split model; a big model; a slow or lossy link; a power loss (only kill -9 of the program).",
  "A real small disk: the free-space refusal is shown with a 3 TiB listing and the 111 GB catalog entry, not on a tmpfs or a quota (a mount needs privileges).",
  "The certificate kind of the connection-test button against a real TLS site (only the download paths were made to fail by certificate).",
];

// the digest of one section of the file: pass / FAIL / skipped steps, bounded
function digestSection(name, s) {
  const steps = (Array.isArray(s && s.steps) ? s.steps : []).slice(0, 80).map((x) => ({
    name: cut(x.name, 220), result: x.ok === true ? "pass" : x.ok === false ? "FAIL" : "skipped", ms: typeof x.ms === "number" ? x.ms : undefined,
    detail: x.detail === undefined ? undefined : cut(x.detail, 320),
  }));
  const count = (r) => steps.filter((x) => x.result === r).length;
  return { name, what: cut(s && s.what, 240), passed: count("pass"), failed: count("FAIL"), skipped: count("skipped"), steps, facts: s && s.facts && typeof s.facts === "object" ? s.facts : {}, rows: Array.isArray(s && s.rows) ? s.rows.slice(0, 40) : undefined };
}

function readNetwork(dir, phases = {}) {
  const text = readOpt(dir, "network.json");
  const ph = phases.net_validate ? { status: phases.net_validate.exit_code === 0 ? "ok" : "failed", exit_code: phases.net_validate.exit_code, seconds: phases.net_validate.seconds } : { status: "not run" };
  const out = { status: text != null ? "measured" : phases.net_validate || phases.build_release ? "no result file" : "not run", note: NOTE, phase: ph, not_covered: NOT_COVERED };
  if (text == null) return out;
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ...out, status: "unreadable" }; }
  if (!j || j.schema !== "buriti-network/1") return { ...out, status: "unreadable (schema " + cut(j && j.schema, 40) + ")" };
  out.platform = j.platform; out.arch = j.arch; out.node = j.node; out.openssl = j.openssl || null;
  out.binary = j.binary || null;
  out.summary = j.summary || null;
  out.sections = Object.entries(j.sections || {}).map(([k, v]) => digestSection(k, v));
  out.findings = out.sections.flatMap((s) => s.steps.filter((x) => x.result === "FAIL").map((x) => ({ section: s.name, step: x.name, detail: x.detail })));
  out.classification = (j.sections && j.sections.classify && Array.isArray(j.sections.classify.rows) ? j.sections.classify.rows : []).slice(0, 40);
  out.notes = (j.notes || []).slice(0, 10).map((n) => cut(n, 300));
  return out;
}

function renderMd(L, n) {
  if (!n || n.status === "not run") return;
  L.push("## Network paths of the release program (validate-network; timings noisy, NOT a speed claim)");
  L.push("- phase: " + n.phase.status + (n.phase.seconds !== undefined ? ", " + n.phase.seconds + " s" : "") + "; " + (n.status === "measured" ? `${n.platform}/${n.arch}, node ${n.node}, ${n.openssl || "openssl not found"}` : n.status));
  if (n.status === "measured") {
    if (n.summary) L.push("- steps: " + n.summary.passed + " passed, " + n.summary.failed + " FAILED, " + n.summary.skipped + " skipped or not run");
    for (const s of n.sections) {
      L.push("");
      L.push(`### ${s.name}: ${s.what} (${s.passed} pass, ${s.failed} FAIL, ${s.skipped} skipped)`);
      for (const x of s.steps) L.push(`- ${x.result}: ${x.name}${x.detail ? " -- " + x.detail : ""}`);
      if (Object.keys(s.facts).length) L.push("- facts: " + cut(JSON.stringify(s.facts), 900));
    }
    if (n.classification.length) {
      L.push("");
      L.push("### Failure kinds (D147): expected code against observed");
      L.push("| case | via | expected | observed |");
      L.push("|---|---|---|---|");
      for (const r of n.classification) L.push(`| ${r.case} | ${r.via} | ${r.expected} | ${r.observed}${r.expected === r.observed ? "" : " **DIFFERENT**"} |`);
    }
    if (n.findings.length) {
      L.push("");
      L.push("**Failed steps (each is a difference between the documented behaviour and what the program did, or a lab problem; read the detail):**");
      for (const f of n.findings) L.push(`- ${f.section}: ${f.step} -- ${f.detail || ""}`);
    }
    for (const x of n.notes) L.push("- note: " + x);
  }
  L.push("");
  L.push("Not covered by this workflow:");
  for (const x of n.not_covered) L.push("- " + x);
  L.push("");
}

module.exports = { readNetwork, renderMd, digestSection, NOT_COVERED };
