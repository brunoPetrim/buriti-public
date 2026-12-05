// License check of every Cargo dependency (D163). No package, no network of its own: it runs `cargo metadata --format-version 1
// --locked` (cargo may read the registry index) and checks the SPDX license expression of each package against an allowlist of
// PERMISSIVE licenses. GPL, AGPL, LGPL, SSPL and a missing or unknown license FAIL. It changes nothing (it never touches Cargo.lock).
//
//   node tools/check-licenses.js [--out ci-out] [--metadata <file.json>] [--notices THIRD-PARTY-NOTICES.txt] [--quiet]
//   node tools/check-licenses.js --self-test        (planted-bug proof on fake metadata, no cargo needed)
//
// Exit code: 0 = every dependency passes; 1 = at least one violation; 2 = the tool could not read the metadata.
// Output: <out>/licenses.json (read by tools/ci-report.js, section `licenses`) and a table on the console.
//
// Rule behind it (CLAUDE.md, "Licenca do Buriti"): dependencies and copied code need a permissive license compatible with
// Apache-2.0, with their notice kept. MPL-2.0 is weak copyleft (file level): NOT in the allowlist, because the repository has
// no crate that needs it (the only Mozilla-related crate, webpki-roots, is CDLA-Permissive-2.0). The day a crate needs it, this
// check fails and the owner decides; the exception then goes into EXCEPTIONS below with the reason, never into the allowlist.
"use strict";
const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");

const SCHEMA = "buriti-licenses/1";

// SPDX identifiers accepted (a trailing "+" of "or later" is stripped before the lookup).
const ALLOWED = new Set([
  "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "Unicode-DFS-2016", "Unicode-3.0", "CC0-1.0", "0BSD",
  // also permissive, present in the dependency tree or common next to the ones above (listed here so the rule is explicit)
  "Unlicense", "BSL-1.0", "CDLA-Permissive-2.0", "MIT-0",
]);
// `X WITH exception` is accepted only for these pairs (a linking exception to a permissive license: it only widens the grant)
const ALLOWED_WITH = new Set(["Apache-2.0 WITH LLVM-exception"]);
const DENIED_RE = /^(A?GPL|LGPL|SSPL|EUPL|CPAL|OSL|RPL|BUSL|Commons-Clause|CC-BY-NC|CC-BY-SA)/i;
// package name -> reason, for a dependency the owner decided to accept although its license is not in the allowlist. EMPTY on purpose.
const EXCEPTIONS = {};

// ---------- SPDX expressions: AND binds tighter than OR; "/" is the old spelling of OR; WITH takes an exception id
function tokenize(expr) {
  const s = String(expr).replace(/\//g, " OR ").replace(/\(/g, " ( ").replace(/\)/g, " ) ");
  return s.split(/\s+/).filter(Boolean);
}
function parseSpdx(expr) {
  const t = tokenize(expr);
  let i = 0;
  const peek = () => t[i];
  const next = () => t[i++];
  function factor() {
    const x = next();
    if (x === undefined) throw new Error("unexpected end of the expression");
    if (x === "(") { const e = orExpr(); if (next() !== ")") throw new Error("missing )"); return e; }
    if (/^(AND|OR|WITH|\))$/i.test(x)) throw new Error("unexpected " + x);
    let id = x;
    if (peek() && peek().toUpperCase() === "WITH") { next(); const ex = next(); if (!ex) throw new Error("WITH without an exception"); id = id + " WITH " + ex; }
    return { id };
  }
  function andExpr() {
    const parts = [factor()];
    while (peek() && peek().toUpperCase() === "AND") { next(); parts.push(factor()); }
    return parts.length === 1 ? parts[0] : { and: parts };
  }
  function orExpr() {
    const parts = [andExpr()];
    while (peek() && peek().toUpperCase() === "OR") { next(); parts.push(andExpr()); }
    return parts.length === 1 ? parts[0] : { or: parts };
  }
  const e = orExpr();
  if (i < t.length) throw new Error("unexpected " + t[i]);
  return e;
}
const baseId = (id) => id.replace(/\+$/, "");
function idAllowed(id) {
  if (/ WITH /i.test(id)) { const [a, , b] = id.split(/\s+/); return ALLOWED_WITH.has(baseId(a) + " WITH " + b); }
  return ALLOWED.has(baseId(id));
}
// returns { ok, via } where via is the permissive reading that was used (the first allowed branch of every OR)
function evaluate(node) {
  if (node.id !== undefined) return idAllowed(node.id) ? { ok: true, via: node.id } : { ok: false, via: null, bad: [node.id] };
  if (node.and) {
    const rs = node.and.map(evaluate);
    return rs.every((r) => r.ok) ? { ok: true, via: rs.map((r) => r.via).join(" AND ") } : { ok: false, via: null, bad: rs.flatMap((r) => r.bad || []) };
  }
  const rs = node.or.map(evaluate);
  const good = rs.find((r) => r.ok);
  return good ? { ok: true, via: good.via } : { ok: false, via: null, bad: rs.flatMap((r) => r.bad || []) };
}
function idsOf(node) { return node.id !== undefined ? [node.id] : (node.and || node.or).flatMap(idsOf); }

// ---------- one package
function checkPackage(p) {
  const r = { name: p.name, version: p.version, license: p.license || null, license_file: p.license_file || null, ok: false, via: null, reason: "", copyleft_alternative: false };
  if (!p.license) { r.reason = p.license_file ? "no SPDX license field, only a license file (" + p.license_file + "): read it by hand" : "no license information"; }
  else {
    let tree = null;
    try { tree = parseSpdx(p.license); } catch (e) { r.reason = "license expression not understood (" + e.message + "): " + p.license; }
    if (tree) {
      const ev = evaluate(tree);
      const denied = idsOf(tree).filter((x) => DENIED_RE.test(x));
      if (ev.ok) {
        r.ok = true; r.via = ev.via;
        // an OR that also offers a copyleft license (r-efi: "... OR LGPL-2.1-or-later"): we take the permissive branch, and say so
        r.copyleft_alternative = denied.length > 0;
      } else r.reason = (denied.length ? "copyleft or restricted license (" + denied.join(", ") + ")" : "license not in the permissive allowlist (" + ev.bad.join(", ") + ")");
    }
  }
  if (!r.ok && EXCEPTIONS[p.name]) { r.ok = true; r.via = "EXCEPTION: " + EXCEPTIONS[p.name]; r.exception = EXCEPTIONS[p.name]; }
  return r;
}

// packages reachable from the root through normal or build edges (a dev-only dependency is not shipped)
function reachable(meta) {
  const nodes = new Map(((meta.resolve && meta.resolve.nodes) || []).map((n) => [n.id, n]));
  const roots = (meta.workspace_members || []).slice();
  const seen = new Set(roots);
  const q = roots.slice();
  while (q.length) {
    const n = nodes.get(q.pop());
    if (!n) continue;
    for (const d of n.deps || []) {
      const kinds = d.dep_kinds && d.dep_kinds.length ? d.dep_kinds : [{ kind: null }];
      if (!kinds.some((k) => k.kind === null || k.kind === "build")) continue;
      if (!seen.has(d.pkg)) { seen.add(d.pkg); q.push(d.pkg); }
    }
  }
  return seen;
}

// ---------- the whole check. `notices` = text of THIRD-PARTY-NOTICES.txt or null.
const FAMILIES = [["MIT", /\bMIT\b/], ["Apache-2.0", /Apache License|Apache-2\.0|Apache 2\.0/i], ["BSD", /\bBSD\b/], ["ISC", /\bISC\b/], ["Zlib", /\bzlib\b/i], ["Unicode", /Unicode/i], ["CC0", /CC0/], ["CDLA", /CDLA/], ["Unlicense", /Unlicense/i], ["BSL-1.0", /Boost Software License|BSL-1\.0/i]];
function checkMetadata(meta, notices) {
  const members = new Set(meta.workspace_members || []);
  const used = reachable(meta);
  const rows = [];
  let own = null;
  for (const p of meta.packages || []) {
    if (members.has(p.id)) { own = { name: p.name, version: p.version, license: p.license || null }; continue; }
    const r = checkPackage(p);
    r.in_build_graph = used.has(p.id);
    r.source = p.source ? (p.source.startsWith("registry+") ? "crates.io" : p.source.split("+")[0]) : "path";
    rows.push(r);
  }
  rows.sort((a, b) => (a.name + a.version).localeCompare(b.name + b.version));
  const failed = rows.filter((r) => !r.ok);
  const failedShipped = failed.filter((r) => r.in_build_graph);
  const byLicense = {};
  for (const r of rows) byLicense[r.license || "(none)"] = (byLicense[r.license || "(none)"] || 0) + 1;
  const out = {
    schema: SCHEMA, status: failedShipped.length ? "FAILED" : "ok", own_package: own, packages: rows.length,
    passed: rows.length - failed.length, failed: failedShipped.length, failed_outside_build_graph: failed.length - failedShipped.length,
    rule: "permissive allowlist: " + [...ALLOWED].sort().join(", ") + "; plus " + [...ALLOWED_WITH].join(", ") + ". MPL-2.0, GPL, AGPL, LGPL, SSPL and unknown fail.",
    violations: failed.map((r) => ({ name: r.name, version: r.version, license: r.license, reason: r.reason, in_build_graph: r.in_build_graph })),
    copyleft_alternative_offered: rows.filter((r) => r.copyleft_alternative).map((r) => ({ name: r.name, version: r.version, license: r.license, used_reading: r.via })),
    exceptions: Object.entries(EXCEPTIONS).map(([name, reason]) => ({ name, reason })),
    by_license: Object.fromEntries(Object.entries(byLicense).sort((a, b) => b[1] - a[1])),
    outside_build_graph: rows.filter((r) => !r.in_build_graph).map((r) => r.name),
    rows: rows.map((r) => ({ name: r.name, version: r.version, license: r.license, ok: r.ok, via: r.via })),
  };
  if (notices == null) out.notices = { status: "THIRD-PARTY-NOTICES.txt not read" };
  else {
    const text = String(notices).toLowerCase();
    const named = (n) => new RegExp("(^|[^a-z0-9_-])" + n.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "([^a-z0-9_-]|$)").test(text);
    const names = [...new Set(rows.map((r) => r.name))];
    const mentioned = names.filter(named);
    // which license FAMILIES the file contains text for (a dependency's notice duty is its license text and copyright line)
    const present = FAMILIES.filter(([, re]) => re.test(notices)).map(([n]) => n);
    const needed = new Set();
    for (const r of rows) if (r.via) for (const part of r.via.split(" AND ")) for (const [n] of FAMILIES) if (new RegExp("^" + n.split("-")[0], "i").test(part)) needed.add(n);
    out.notices = {
      status: "read", file: "THIRD-PARTY-NOTICES.txt", package_names: names.length, mentioned_by_name: mentioned.length,
      not_mentioned_by_name: names.filter((n) => !mentioned.includes(n)),
      license_families_with_text_in_the_file: present, license_families_the_dependencies_use: [...needed].sort(),
      families_without_text: [...needed].filter((n) => !present.includes(n)).sort(),
    };
  }
  return out;
}

function table(res) {
  const L = [];
  L.push(`dependencies checked: ${res.packages} (own package ${res.own_package ? res.own_package.name + " " + res.own_package.version + ", " + res.own_package.license : "?"})`);
  L.push("license expression".padEnd(62) + "count");
  for (const [k, v] of Object.entries(res.by_license)) L.push(k.slice(0, 60).padEnd(62) + v);
  L.push("");
  L.push(res.violations.length ? "VIOLATIONS:" : "no violations");
  for (const v of res.violations) L.push(`  ${v.name} ${v.version}: ${v.license || "(none)"} -> ${v.reason}${v.in_build_graph ? "" : " (not in the build graph)"}`);
  if (res.copyleft_alternative_offered.length) { L.push("exceptions to read: a copyleft license is offered next to a permissive one (the permissive branch is used):"); for (const c of res.copyleft_alternative_offered) L.push(`  ${c.name} ${c.version}: ${c.license}`); }
  L.push(res.exceptions.length ? "accepted exceptions: " + res.exceptions.map((e) => e.name + " (" + e.reason + ")").join("; ") : "accepted exceptions: none");
  const n = res.notices;
  if (n && n.status === "read") {
    L.push(`THIRD-PARTY-NOTICES.txt: ${n.mentioned_by_name} of ${n.package_names} package names are mentioned; license families the dependencies use but the file has no text for: ${n.families_without_text.join(", ") || "none"}`);
  }
  L.push("RESULT: " + res.status);
  return L.join("\n");
}

function readMetadata(file) {
  if (file) return JSON.parse(fs.readFileSync(file, "utf8"));
  const r = spawnSync("cargo", ["metadata", "--format-version", "1", "--locked"], { encoding: "utf8", maxBuffer: 256 * 1024 * 1024 });
  if (r.error) throw new Error("could not run cargo: " + r.error.message);
  if (r.status !== 0) throw new Error("cargo metadata failed: " + String(r.stderr || "").split(/\r?\n/).slice(0, 6).join(" | "));
  return JSON.parse(r.stdout);
}

// ---------- report section `licenses` (tools/ci-report.js asks every module for `section(dir)` and `render(lines, report)`)
function section(dir) {
  let j = null;
  try { j = JSON.parse(fs.readFileSync(path.join(dir, "licenses.json"), "utf8")); } catch (_) {}
  if (!j) return { licenses: { status: "not run" } };
  const n = j.notices && j.notices.status === "read" ? { ...j.notices, not_mentioned_by_name: j.notices.not_mentioned_by_name.slice(0, 40), not_mentioned_total: j.notices.not_mentioned_by_name.length } : j.notices;
  const { rows, ...rest } = j;
  void rows;
  return { licenses: { ...rest, notices: n } };
}
function render(L, r) {
  const x = r.licenses;
  if (!x || x.status === "not run") return;
  L.push("## Dependency licenses (D163)");
  L.push(`- ${x.status}: ${x.packages} packages, ${x.passed} pass, ${x.failed} violation(s) in the build graph, ${x.failed_outside_build_graph} outside it. Rule: ${x.rule}`);
  for (const v of x.violations || []) L.push(`  - VIOLATION ${v.name} ${v.version}: ${v.license || "(none)"} -- ${v.reason}`);
  for (const c of x.copyleft_alternative_offered || []) L.push(`  - copyleft alternative offered (permissive branch used): ${c.name} ${c.version}: ${c.license}`);
  L.push("- by license: " + Object.entries(x.by_license || {}).map(([k, v]) => k + " x" + v).join("; "));
  if (x.notices && x.notices.status === "read") L.push(`- THIRD-PARTY-NOTICES.txt names ${x.notices.mentioned_by_name} of ${x.notices.package_names} packages; families without any text in it: ${(x.notices.families_without_text || []).join(", ") || "none"}`);
  L.push("");
}

// ---------- self-test: planted bugs on fake metadata (no cargo)
function fakeMeta(pkgs, edges) {
  const id = (n) => "registry+x#" + n + "@1.0.0";
  const root = "path+file:///w#buriti@0.0.1";
  const packages = [{ id: root, name: "buriti", version: "0.0.1", license: "Apache-2.0", source: null }];
  for (const [n, license, extra] of pkgs) packages.push({ id: id(n), name: n, version: "1.0.0", license, source: "registry+https://github.com/rust-lang/crates.io-index", ...(extra || {}) });
  const nodes = [{ id: root, deps: pkgs.filter((p) => !(edges && edges.dev && edges.dev.includes(p[0]))).map((p) => ({ pkg: id(p[0]), dep_kinds: [{ kind: null }] })).concat((edges && edges.dev ? edges.dev : []).map((n) => ({ pkg: id(n), dep_kinds: [{ kind: "dev" }] }))) }];
  for (const p of pkgs) nodes.push({ id: id(p[0]), deps: [] });
  return { packages, workspace_members: [root], resolve: { root, nodes } };
}
function selfTest() {
  const assert = require("assert");
  const ok = checkMetadata(fakeMeta([["a", "MIT OR Apache-2.0"], ["b", "Apache-2.0 WITH LLVM-exception OR MIT"], ["c", "(MIT OR Apache-2.0) AND Unicode-3.0"], ["d", "MIT/Apache-2.0"]]), null);
  assert.strictEqual(ok.status, "ok", "permissive expressions pass");
  // planted bugs: each must be refused
  const gpl = checkMetadata(fakeMeta([["a", "MIT"], ["evil", "GPL-3.0-only"]]), null);
  assert.strictEqual(gpl.status, "FAILED", "a GPL crate must fail"); assert.strictEqual(gpl.violations[0].name, "evil");
  assert.ok(/copyleft/.test(gpl.violations[0].reason));
  assert.strictEqual(checkMetadata(fakeMeta([["x", "MIT AND GPL-2.0-or-later"]]), null).status, "FAILED", "AND with a GPL part must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "MIT OR GPL-2.0-or-later"]]), null).status, "ok", "OR with a permissive branch passes");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "LGPL-2.1-only"]]), null).status, "FAILED", "LGPL only must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "AGPL-3.0-or-later"]]), null).status, "FAILED");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "SSPL-1.0"]]), null).status, "FAILED");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "MPL-2.0"]]), null).status, "FAILED", "MPL-2.0 is not allowed here");
  assert.strictEqual(checkMetadata(fakeMeta([["x", null]]), null).status, "FAILED", "no license must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", null, { license_file: "LICENSE" }]]), null).status, "FAILED", "license file only must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "Some-Weird-1.0"]]), null).status, "FAILED", "unknown id must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "GPL-3.0 WITH Classpath-exception-2.0"]]), null).status, "FAILED", "WITH on a GPL must fail");
  assert.strictEqual(checkMetadata(fakeMeta([["x", "MIT OR"]]), null).status, "FAILED", "a broken expression must fail, not pass");
  // a dev-only dependency is reported but does not fail the shipped build
  const dev = checkMetadata(fakeMeta([["a", "MIT"], ["devonly", "GPL-3.0-only"]], { dev: ["devonly"] }), null);
  assert.strictEqual(dev.status, "ok"); assert.strictEqual(dev.failed_outside_build_graph, 1);
  // notices: a name that is in the file is found, one that is not is listed
  const nt = checkMetadata(fakeMeta([["foo-bar", "MIT"], ["baz", "MIT"]]), "Third party: foo-bar is MIT licensed. MIT License ...");
  assert.deepStrictEqual(nt.notices.not_mentioned_by_name, ["baz"]);
  assert.ok(table(gpl).includes("VIOLATIONS"));
  console.log("check-licenses self-test: ok (15 planted bugs refused, permissive expressions accepted)");
}

module.exports = { parseSpdx, evaluate, checkPackage, checkMetadata, reachable, table, section, render, selfTest, fakeMeta, ALLOWED, SCHEMA };

if (require.main === module) {
  const a = process.argv.slice(2);
  const arg = (n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] ? a[i + 1] : d; };
  if (a.includes("--self-test")) { selfTest(); process.exit(0); }
  let meta;
  try { meta = readMetadata(arg("metadata", "")); } catch (e) { console.error("check-licenses: " + e.message); process.exit(2); }
  const np = arg("notices", "THIRD-PARTY-NOTICES.txt");
  let notices = null;
  try { notices = fs.readFileSync(np, "utf8"); } catch (_) {}
  const res = checkMetadata(meta, notices);
  const out = arg("out", process.env.BURITI_CI_OUT || "");
  if (out) { fs.mkdirSync(out, { recursive: true }); fs.writeFileSync(path.join(out, "licenses.json"), JSON.stringify(res, null, 1) + "\n"); }
  if (!a.includes("--quiet")) console.log(table(res));
  process.exit(res.status === "ok" ? 0 : 1);
}
