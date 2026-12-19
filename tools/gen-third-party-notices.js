// Third-party notices for the Rust dependencies (D165). Plain node, no cargo, no network: it reads Cargo.lock and the crate sources that
// cargo already unpacked in the local registry (READ ONLY; nothing from those crates is built or run) and writes the generated section
// of THIRD-PARTY-NOTICES.txt: for every dependency that ships, its name, version, SPDX expression, source, authors and the full licence
// text(s) found in the crate (identical texts are written once and every crate is named under its text).
//
//   node tools/gen-third-party-notices.js              write the generated section (the hand-written sections are kept untouched)
//   node tools/gen-third-party-notices.js --check      exit 1 if the file is stale against Cargo.lock / the sources, or a crate has no text
//   node tools/gen-third-party-notices.js --check --strict   also fail on the known gaps listed in KNOWN_GAPS below
//   node tools/gen-third-party-notices.js --self-test  planted-bug proof on a fake registry (the node tests call the same code)
//   options: --root <dir> (default: the repository root), --notices <file>, --registry <dir> (repeatable; default: every directory
//            under $CARGO_HOME/registry/src), --extra-src <dir> (a folder of <name>-<version>/ directories, e.g. .crate files unpacked as DATA)
//
// The four crates of the optional `system-certs` feature (core-foundation, openssl-probe, security-framework, security-framework-sys) are
// not unpacked on a Windows machine. To regenerate with their texts: for each one download
// https://static.crates.io/crates/<name>/<name>-<version>.crate, compare its sha256sum with the checksum of Cargo.lock, unpack it with
// tar into one folder (as DATA, nothing is built) and pass that folder with --extra-src. Their texts are already in the committed file.
// CI runs `--check --strict` with CARGO_HOME pointing at an empty folder (no registry, no network): the lock hash and the file's own consistency.
//
// Which crates ship: the closure of the normal [dependencies] (and [target.*.dependencies]) of Cargo.toml, followed through the same
// tables of each crate's own Cargo.toml and intersected with the edges of Cargo.lock. [dev-dependencies] and [build-dependencies] are NOT
// followed, so test-only and build-only crates (embed-resource, cc, ...) are left out. Cargo.lock is resolved with every feature of the
// workspace turned on, so an optional dependency of a feature that is off by default (system-certs) is still counted: that errs on the
// side of too many notices, never too few. Proc-macro crates are counted too (they are normal dependencies, even though their code is not
// in the binary). Every target (Windows, Linux, macOS, Android) is counted, because the binary is built for all of them.
//
// Check without the registry (CI runners have none): the file carries the SHA-256 of the sorted (name, version, checksum) lines of
// Cargo.lock; a changed lock makes the check fail until the generator is run again. With the registry present the whole section is
// regenerated and compared byte for byte.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { parseSpdx, ALLOWED } = require("./check-licenses.js");

const BEGIN = "<<<BEGIN GENERATED rust-dependencies";
const END = "<<<END GENERATED rust-dependencies>>>";
// Crates whose sources are not unpacked on the development machine (Windows) because they are only compiled for macOS / Linux with the
// optional `system-certs` feature. Reported as a known gap (the check passes, --strict fails) until their sources are supplied with
// --extra-src. When the sources ARE found the entry is ignored.
const KNOWN_GAPS = {
  "core-foundation": "only for macOS with the optional system-certs feature; source not unpacked on the Windows development machine",
  "openssl-probe": "only for Linux/Unix with the optional system-certs feature; source not unpacked on the Windows development machine",
  "security-framework": "only for macOS with the optional system-certs feature; source not unpacked on the Windows development machine",
  "security-framework-sys": "only for macOS with the optional system-certs feature; source not unpacked on the Windows development machine",
};

// ---------- Cargo.lock
function parseLock(text) {
  const pkgs = [];
  for (const block of text.split(/\n\[\[package\]\]\n/).slice(1)) {
    const g = (k) => { const m = block.match(new RegExp("^" + k + ' = "([^"]*)"', "m")); return m ? m[1] : null; };
    const dm = block.match(/^dependencies = \[\n([\s\S]*?)\n\]/m);
    const deps = dm ? [...dm[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]) : [];
    pkgs.push({ name: g("name"), version: g("version"), source: g("source"), checksum: g("checksum"), deps });
  }
  return pkgs;
}
function lockHash(pkgs) {
  const lines = pkgs.filter((p) => p.source).map((p) => `${p.name} ${p.version} ${p.checksum || p.source}`).sort();
  return crypto.createHash("sha256").update(lines.join("\n")).digest("hex");
}
function resolveRef(ref, byName) {
  const m = ref.match(/^(\S+)(?: (\S+))?(?: \((.+)\))?$/);
  const list = byName.get(m[1]) || [];
  if (m[2]) return list.find((p) => p.version === m[2]) || null;
  return list.length === 1 ? list[0] : null;
}

// ---------- Cargo.toml (only what is needed: dependency tables, license, authors, proc-macro)
function unq(s) { return s.replace(/^["']|["']$/g, ""); }
function parseManifest(text) {
  const out = { deps: new Set(), license: null, licenseFile: null, authors: [], procMacro: false };
  let sect = "", depTable = null, depSub = null, inAuthors = false;
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (inAuthors) {
      for (const m of line.matchAll(/"((?:[^"\\]|\\.)*)"/g)) out.authors.push(m[1]);
      if (line.includes("]")) inAuthors = false;
      continue;
    }
    if (!line || line[0] === "#") continue;
    const h = line.match(/^\[([^\[\]].*)\]\s*(#.*)?$/);
    if (h) {
      sect = h[1].trim(); depTable = false; depSub = null;
      let m = sect.match(/^(?:target\..+\.)?dependencies$/);
      if (m) depTable = true;
      else {
        m = sect.match(/^(?:target\..+\.)?dependencies\.(.+)$/);
        if (m) { depSub = unq(m[1].trim()); out.deps.add(depSub); }
      }
      continue;
    }
    if (depTable) {
      const k = line.match(/^("[^"]+"|'[^']+'|[A-Za-z0-9_-]+)\s*(?:\.[A-Za-z-]+)?\s*=/);
      if (k) out.deps.add(unq(k[1]));
      const pk = line.match(/package\s*=\s*"([^"]+)"/);
      if (pk) out.deps.add(pk[1]);
    } else if (depSub) {
      const pk = line.match(/^package\s*=\s*"([^"]+)"/);
      if (pk) out.deps.add(pk[1]);
    } else if (sect === "package") {
      let m;
      if ((m = line.match(/^license\s*=\s*"([^"]*)"/))) out.license = m[1];
      else if ((m = line.match(/^license-file\s*=\s*"([^"]*)"/))) out.licenseFile = m[1];
      else if (/^authors\s*=\s*\[/.test(line)) {
        for (const a of line.matchAll(/"((?:[^"\\]|\\.)*)"/g)) out.authors.push(a[1]);
        if (!line.includes("]")) inAuthors = true;
      }
    } else if (sect === "lib") {
      if (/^proc-macro\s*=\s*true/.test(line)) out.procMacro = true;
    }
  }
  return out;
}

// ---------- which crates ship
function shippedSet(pkgs, rootManifest, readManifest) {
  const byName = new Map();
  for (const p of pkgs) { if (!byName.has(p.name)) byName.set(p.name, []); byName.get(p.name).push(p); }
  const rootPkg = pkgs.find((p) => !p.source);
  const seen = new Map();
  const unreadable = [];
  const queue = [];
  const follow = (p, names) => {
    for (const ref of p.deps) {
      const d = resolveRef(ref, byName);
      if (!d || !d.source || !names.has(d.name) || seen.has(d)) continue;
      seen.set(d, true); queue.push(d);
    }
  };
  if (!rootPkg) throw new Error("Cargo.lock has no root package (a package without a source)");
  follow(rootPkg, rootManifest.deps);
  while (queue.length) {
    const p = queue.shift();
    const mf = readManifest(p);
    if (!mf) { unreadable.push(p); follow(p, new Set(p.deps.map((r) => r.split(" ")[0]))); continue; } // source missing: keep every edge (cautious)
    follow(p, mf.deps);
  }
  return { shipped: [...seen.keys()], unreadable, rootPkg };
}

// ---------- licence texts
const EMAIL_RE = /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g;
function normText(raw) {
  let redacted = 0;
  const t = raw.replace(/\r\n?/g, "\n").replace(/\t/g, "    ").split("\n").map((l) => l.replace(/\s+$/, "")).join("\n").replace(/^\n+|\n+$/g, "")
    .replace(EMAIL_RE, () => { redacted++; return "[e-mail omitted]"; });
  return { text: t, redacted };
}
const LIC_FILE_RE = /licen[sc]e|copying|notice|unlicense|copyright/i;
function licenseFiles(dir, mf) {
  let names = [];
  try { names = fs.readdirSync(dir); } catch (_) { return []; }
  const files = names.filter((n) => LIC_FILE_RE.test(n)).concat(mf && mf.licenseFile ? [mf.licenseFile] : []);
  const out = [];
  for (const n of [...new Set(files)].sort()) {
    const p = path.join(dir, n);
    try {
      if (!fs.statSync(p).isFile()) continue;
      const buf = fs.readFileSync(p);
      if (buf.length === 0 || buf.length > 200000 || buf.includes(0)) continue;
      out.push({ file: n, raw: buf.toString("utf8") });
    } catch (_) {}
  }
  // nested licence files (vendored third-party code inside a crate), up to 4 levels, never in tests/benches/examples
  const SKIP = /^(tests?|benches|examples|target|\.git|node_modules|fuzz|testdata|data)$/i;
  const NESTED = /^(licen[sc]e|copying|unlicense|notice)([-._ ][\w.+ -]*)?$/i;
  const CODE_EXT = /\.(rs|toml|json|py|c|h|s|cc|cpp|js|ts|lock|yml|yaml|in|sh|pl)$/i;
  const walk = (rel, depth) => {
    let ents = [];
    try { ents = fs.readdirSync(path.join(dir, rel), { withFileTypes: true }); } catch (_) { return; }
    for (const e of ents.sort((a, b) => (a.name < b.name ? -1 : 1))) {
      const r = rel ? rel + "/" + e.name : e.name;
      if (e.isDirectory()) { if (depth < 4 && !SKIP.test(e.name)) walk(r, depth + 1); continue; }
      if (rel && e.isFile() && NESTED.test(e.name) && !CODE_EXT.test(e.name)) {
        try {
          const buf = fs.readFileSync(path.join(dir, r));
          if (buf.length && buf.length <= 200000 && !buf.includes(0)) out.push({ file: r, raw: buf.toString("utf8") });
        } catch (_) {}
      }
    }
  };
  walk("", 0);
  return out;
}
// what a text IS (to check each SPDX id of the expression has a matching text, and to label the groups)
function detectKinds(raw) {
  const t = raw.replace(/\s+/g, " ");
  const k = [];
  if (/UNICODE LICENSE|Unicode, Inc\./i.test(t)) k.push("Unicode");
  if (/Apache License,? Version 2\.0/i.test(t) && /TERMS AND CONDITIONS FOR USE/i.test(t)) k.push(/LLVM Exceptions/i.test(t) ? "Apache-2.0 WITH LLVM-exception" : "Apache-2.0");
  if (/Permission is hereby granted, free of charge/i.test(t) && !/^UNICODE LICENSE/i.test(t)) k.push("MIT");
  if (/Redistribution and use in source and binary forms/i.test(t)) k.push(/Neither the name|endorse or promote/i.test(t) ? "BSD-3-Clause" : "BSD-2-Clause");
  if (/Permission to use, copy, modify, and\/or distribute this software for any purpose with or without fee is hereby granted/i.test(t)) k.push(/provided that the above copyright notice/i.test(t) ? "ISC" : "0BSD");
  if (/zlib License|This software is provided 'as-is'/i.test(t)) k.push("Zlib");
  if (/Boost Software License/i.test(t)) k.push("BSL-1.0");
  if (/free and unencumbered software released into the public domain/i.test(t)) k.push("Unlicense");
  if (/CC0|Creative Commons Zero/i.test(t)) k.push("CC0-1.0");
  if (/CDLA|Community Data License/i.test(t)) k.push("CDLA-Permissive-2.0");
  return k.length ? k : ["other"];
}
function copyrightLines(t) {
  const ls = t.split("\n").filter((l) => /^\s*(copyright|\(c\)|©)/i.test(l)).map((l) => l.trim().replace(/\s+/g, " "));
  return ls.slice(0, 2).join(" / ").slice(0, 120);
}
const MIT_BODY = [
  "Permission is hereby granted, free of charge, to any person obtaining a copy",
  "of this software and associated documentation files (the \"Software\"), to deal",
  "in the Software without restriction, including without limitation the rights",
  "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell",
  "copies of the Software, and to permit persons to whom the Software is",
  "furnished to do so, subject to the following conditions:",
  "",
  "The above copyright notice and this permission notice shall be included in all",
  "copies or substantial portions of the Software.",
  "",
  "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR",
  "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,",
  "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE",
  "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER",
  "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,",
  "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE",
  "SOFTWARE.",
].join("\n");
const BSD3_BODY = [
  "Redistribution and use in source and binary forms, with or without",
  "modification, are permitted provided that the following conditions are met:",
  "",
  "1. Redistributions of source code must retain the above copyright notice, this",
  "   list of conditions and the following disclaimer.",
  "",
  "2. Redistributions in binary form must reproduce the above copyright notice,",
  "   this list of conditions and the following disclaimer in the documentation",
  "   and/or other materials provided with the distribution.",
  "",
  "3. Neither the name of the copyright holder nor the names of its",
  "   contributors may be used to endorse or promote products derived from",
  "   this software without specific prior written permission.",
  "",
  "THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS \"AS IS\"",
  "AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE",
  "IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE",
  "DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE",
  "FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL",
  "DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR",
  "SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER",
  "CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,",
  "OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE",
  "OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.",
].join("\n");

// the permissive reading of an SPDX expression (the OR branches that are not on the allowlist are dropped); leaves = ids that apply
function usedReading(expr) {
  if (!expr) return { text: null, leaves: [] };
  let ast;
  try { ast = parseSpdx(expr); } catch (_) { return { text: null, leaves: [] }; }
  const ok = (id) => ALLOWED.has(id.replace(/\+$/, "")) || /^Apache-2\.0 WITH LLVM-exception$/.test(id);
  const walk = (n) => {
    if (n.id !== undefined) return ok(n.id) ? { t: n.id, l: [n.id] } : null;
    if (n.and) { const r = n.and.map(walk); if (r.some((x) => !x)) return null; return { t: r.map((x) => (x.t.includes(" OR ") ? "(" + x.t + ")" : x.t)).join(" AND "), l: r.flatMap((x) => x.l) }; }
    const r = n.or.map(walk).filter(Boolean);
    return r.length ? { t: r.map((x) => x.t).join(" OR "), l: r.flatMap((x) => x.l) } : null;
  };
  const w = walk(ast);
  return w ? { text: w.t, leaves: w.l, ast } : { text: null, leaves: [] };
}
// does a recognised text kind satisfy an SPDX id
function kindMatches(kind, id) {
  const b = id.replace(/\+$/, "");
  if (kind === b) return true;
  if (b === "Apache-2.0" && kind === "Apache-2.0 WITH LLVM-exception") return true;
  if (b === "Unicode-3.0" || b === "Unicode-DFS-2016") return kind === "Unicode";
  return false;
}
// does the SPDX expression hold given the set of text kinds present
function satisfied(ast, kinds) {
  if (ast.id !== undefined) return [...kinds].some((k) => kindMatches(k, ast.id));
  if (ast.and) return ast.and.every((x) => satisfied(x, kinds));
  return ast.or.some((x) => satisfied(x, kinds));
}

function cleanAuthors(list) {
  return list.map((a) => a.replace(/<[^>]*>/g, "").replace(EMAIL_RE, "").replace(/\s+/g, " ").trim()).filter(Boolean);
}

// ---------- the generation
function findRegistries(opts) {
  if (opts.registries && opts.registries.length) return opts.registries;
  const home = process.env.CARGO_HOME || path.join(os.homedir(), ".cargo");
  const base = path.join(home, "registry", "src");
  let dirs = [];
  try { dirs = fs.readdirSync(base).map((d) => path.join(base, d)).filter((d) => fs.statSync(d).isDirectory()); } catch (_) {}
  return dirs;
}
function sourceLabel(src) {
  if (!src) return "path";
  if (src.startsWith("registry+https://github.com/rust-lang/crates.io-index")) return "crates.io";
  if (src.startsWith("sparse+https://index.crates.io")) return "crates.io";
  return src.replace(/#.*$/, "");
}

function analyse(opts) {
  const root = opts.root;
  const lockText = fs.readFileSync(path.join(root, "Cargo.lock"), "utf8");
  const pkgs = parseLock(lockText);
  const rootManifest = parseManifest(fs.readFileSync(path.join(root, "Cargo.toml"), "utf8"));
  const dirs = findRegistries(opts).concat(opts.extraSrc || []);
  const srcDir = (p) => { for (const d of dirs) { const x = path.join(d, `${p.name}-${p.version}`); if (fs.existsSync(path.join(x, "Cargo.toml"))) return x; } return null; };
  const manifestCache = new Map();
  const readManifest = (p) => {
    if (manifestCache.has(p)) return manifestCache.get(p);
    const d = srcDir(p);
    let m = null;
    if (d) { try { m = parseManifest(fs.readFileSync(path.join(d, "Cargo.toml"), "utf8")); } catch (_) {} }
    manifestCache.set(p, m);
    return m;
  };
  const { shipped, unreadable, rootPkg } = shippedSet(pkgs, rootManifest, readManifest);
  shipped.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : a.version < b.version ? -1 : a.version > b.version ? 1 : 0));

  const apachePath = path.join(root, "LICENSE");
  let apacheStd = null;
  try { const t = fs.readFileSync(apachePath, "utf8"); if (/Apache License/.test(t) && /Version 2\.0/.test(t)) apacheStd = t; } catch (_) {}

  const groups = new Map(); // text -> {text, kind, crates:Set, files:Set}
  const rows = [];
  let redacted = 0;
  const addText = (raw, row, fileLabel) => {
    const n = normText(raw);
    redacted += n.redacted;
    if (!n.text) return;
    let g = groups.get(n.text);
    if (!g) { g = { text: n.text, kinds: detectKinds(n.text), rows: new Set() }; groups.set(n.text, g); }
    g.rows.add(row);
    row.groups.push({ g, file: fileLabel });
  };
  for (const p of shipped) {
    const mf = readManifest(p);
    const d = srcDir(p);
    const row = { name: p.name, version: p.version, source: sourceLabel(p.source), license: mf ? mf.license : null, authors: mf ? cleanAuthors(mf.authors) : [], procMacro: !!(mf && mf.procMacro), groups: [], synthesized: null, gap: null, note: [] };
    if (!d) {
      row.gap = KNOWN_GAPS[p.name] || "source not found in the registry";
      row.known = !!KNOWN_GAPS[p.name];
    } else {
      for (const f of licenseFiles(d, mf)) addText(f.raw, row, f.file);
      const used = usedReading(row.license);
      if (!row.groups.length) {
        // no licence file in the crate: standard text of the declared licence, with the copyright line built from the Cargo.toml authors
        const leaves = used.leaves;
        const au = row.authors.length ? row.authors.join(", ") : null;
        // holders checked by hand against the upstream licence files on 2026-12-04 (the Cargo.toml authors differ from the copyright line)
        const HOLDER_OVERRIDE = { "alloc-stdlib": "2016 Dropbox, Inc.", "winapi-i686-pc-windows-gnu": "2015-2018 The winapi-rs Developers", "winapi-x86_64-pc-windows-gnu": "2015-2018 The winapi-rs Developers", "profiling": "2020 Philip Degarmo and other contributors", "objc2-foundation": "Mads Marquart" };
        const holder = HOLDER_OVERRIDE[p.name] || au || `the ${p.name} authors`;
        let std = null, stdId = null;
        if (leaves.includes("Apache-2.0") && (!au || !leaves.includes("MIT")) && apacheStd) { std = apacheStd; stdId = "Apache-2.0"; }
        else if (leaves.includes("MIT")) { std = `MIT License\n\nCopyright (c) ${holder}\n\n${MIT_BODY}`; stdId = "MIT"; }
        else if (leaves.includes("BSD-3-Clause")) { std = `BSD 3-Clause License\n\nCopyright (c) ${holder}\nAll rights reserved.\n\n${BSD3_BODY}`; stdId = "BSD-3-Clause"; }
        else if (leaves.includes("Apache-2.0") && apacheStd) { std = apacheStd; stdId = "Apache-2.0"; }
        if (std) { addText(std, row, "(standard " + stdId + " text)"); row.synthesized = stdId; }
        else row.gap = "no licence file in the crate and no standard text for " + (row.license || "an unknown licence");
      }
      if (row.groups.length) {
        const kinds = new Set(row.groups.flatMap((x) => x.g.kinds));
        const used2 = usedReading(row.license);
        if (used2.ast && !row.synthesized && !satisfied(used2.ast, kinds)) row.note.push("no text recognised for part of the declared licence");
      }
    }
    rows.push(row);
  }
  // group ids: sorted by kind, then label, then content hash (deterministic)
  const glist = [...groups.values()].map((g) => ({ g, label: copyrightLines(g.text), hash: crypto.createHash("sha256").update(g.text).digest("hex") }));
  glist.sort((a, b) => (a.g.kinds[0] < b.g.kinds[0] ? -1 : a.g.kinds[0] > b.g.kinds[0] ? 1 : a.label < b.label ? -1 : a.label > b.label ? 1 : a.hash < b.hash ? -1 : 1));
  glist.forEach((x, i) => { x.g.id = "T" + String(i + 1).padStart(3, "0"); });
  return { pkgs, rows, glist, shipped, unreadable, rootPkg, lockHash: lockHash(pkgs), redacted, registries: dirs, nonShippedCount: pkgs.filter((p) => p.source).length - shipped.length };
}

function render(a) {
  const L = [];
  const rule = "-".repeat(78);
  L.push(`${BEGIN} lock=${a.lockHash}>>>`);
  L.push("");
  L.push("Rust dependencies");
  L.push("");
  L.push("This section is generated by tools/gen-third-party-notices.js from Cargo.lock and the crate sources. Do not edit it by hand:");
  L.push("run the generator again (node tools/gen-third-party-notices.js) after any change to Cargo.lock; --check fails when it is stale.");
  L.push("Every crate below is distributed under the licence text(s) listed for it (an OR in the expression is a choice of the licensee:");
  L.push("the permissive reading is the one used here). The licence texts are copied from the crate's own files; e-mail addresses in them are");
  L.push("replaced by [e-mail omitted]. A crate that ships no licence file gets the standard text of its declared licence, marked as such.");
  L.push("");
  const gaps = a.rows.filter((r) => r.gap);
  L.push(`Crates: ${a.rows.length}. Distinct licence texts: ${a.glist.length}. Crates with a known gap: ${gaps.length}.`);
  L.push("");
  L.push("Index (name version | SPDX expression | permissive reading used | source | authors | texts)");
  L.push(rule);
  for (const r of a.rows) {
    const used = usedReading(r.license);
    const ids = [...new Set(r.groups.map((x) => x.g.id))].sort();
    const texts = r.gap ? `NONE (${r.known ? "KNOWN-GAP" : "MISSING"}: ${r.gap})` : ids.join(",") + (r.synthesized ? ` (standard ${r.synthesized} text; the crate ships no licence file)` : "");
    L.push(`- ${r.name} ${r.version} | ${r.license || "(none declared)"} | ${used.text || "-"} | ${r.source} | ${r.authors.length ? r.authors.join("; ") : "(no authors declared)"} | texts: ${texts}${r.note.length ? " | note: " + r.note.join("; ") : ""}`);
  }
  L.push("");
  L.push("Licence texts");
  L.push(rule);
  for (const x of a.glist) {
    L.push("");
    L.push(`[${x.g.id}] ${x.g.kinds.join(" + ")}${x.label ? " | " + x.label : ""}`);
    const names = [...x.g.rows].sort((p, q) => (p.name + " " + p.version < q.name + " " + q.version ? -1 : 1)).map((r) => `${r.name} ${r.version}`);
    L.push("Applies to: " + names.join(", "));
    L.push("");
    L.push(x.g.text);
    L.push("");
    L.push(rule);
  }
  L.push("");
  L.push(END);
  return L.join("\n") + "\n";
}

function splice(existing, section) {
  const b = existing.indexOf(BEGIN), e = existing.indexOf(END);
  if (b >= 0 && e > b) {
    const after = existing.slice(e + END.length).replace(/^\r?\n/, "");
    return existing.slice(0, b) + section + after;
  }
  return existing.replace(/\s*$/, "\n\n") + section;
}

function generate(opts) {
  const a = analyse(opts);
  const section = render(a);
  const np = opts.notices || path.join(opts.root, "THIRD-PARTY-NOTICES.txt");
  const existing = fs.existsSync(np) ? fs.readFileSync(np, "utf8") : "";
  return { analysis: a, section, file: splice(existing, section), path: np, existing };
}

// ---------- the check
function sectionOf(text) {
  const b = text.indexOf(BEGIN), e = text.indexOf(END);
  if (b < 0 || e < b) return null;
  return text.slice(b, e + END.length) + "\n";
}
function check(opts) {
  const problems = [], warnings = [], info = {};
  const root = opts.root;
  const np = opts.notices || path.join(root, "THIRD-PARTY-NOTICES.txt");
  let text;
  try { text = fs.readFileSync(np, "utf8"); } catch (_) { return { ok: false, problems: ["THIRD-PARTY-NOTICES.txt cannot be read"], warnings, info }; }
  const sec = sectionOf(text);
  if (!sec) return { ok: false, problems: ["the generated section (BEGIN/END markers) is missing: run node tools/gen-third-party-notices.js"], warnings, info };
  const pkgs = parseLock(fs.readFileSync(path.join(root, "Cargo.lock"), "utf8"));
  const want = lockHash(pkgs);
  const have = (sec.match(/lock=([0-9a-f]{64})>>>/) || [])[1];
  if (have !== want) problems.push("stale: the lock hash in THIRD-PARTY-NOTICES.txt does not match Cargo.lock (run the generator)");
  // the index and the texts, read back from the file itself
  const ids = new Set([...sec.matchAll(/^\[(T\d{3})\] /gm)].map((m) => m[1]));
  const bodyOk = new Set();
  for (const m of sec.matchAll(/^\[(T\d{3})\] [^\n]*\nApplies to: [^\n]+\n\n([\s\S]*?)\n\n-{78}$/gm)) if (m[2].trim().length > 0) bodyOk.add(m[1]);
  for (const id of ids) if (!bodyOk.has(id)) problems.push(`licence text ${id} is empty or damaged`);
  const rows = [...sec.matchAll(/^- (\S+) (\S+) \| .*\| texts: (.*)$/gm)];
  info.crates = rows.length; info.distinct_texts = ids.size;
  let gapsKnown = 0;
  for (const m of rows) {
    const t = m[3].split(" | note:")[0];
    if (/^NONE \(KNOWN-GAP/.test(t)) { gapsKnown++; warnings.push(`${m[1]} ${m[2]}: no licence text (known gap)`); continue; }
    if (/^NONE/.test(t)) { problems.push(`${m[1]} ${m[2]}: no licence text`); continue; }
    const refs = (t.match(/T\d{3}/g) || []).filter((x, i, arr) => arr.indexOf(x) === i);
    if (!refs.length) problems.push(`${m[1]} ${m[2]}: no licence text`);
    for (const r of refs) if (!bodyOk.has(r)) problems.push(`${m[1]} ${m[2]}: refers to text ${r}, which is missing`);
  }
  info.known_gaps = gapsKnown;
  if (opts.strict && gapsKnown) problems.push(`${gapsKnown} crate(s) with a known gap (--strict)`);
  if (!rows.length) problems.push("the index has no crate lines");
  // with the registry: every shipped crate is in the index and the whole section is identical to a fresh generation
  const regs = findRegistries(opts).concat(opts.extraSrc || []);
  if (regs.length) {
    let fresh = null;
    try { fresh = render(analyse(opts)); } catch (e) { problems.push("could not regenerate: " + e.message); }
    if (fresh !== null) {
      info.full_compare = true;
      if (fresh !== sec) {
        const a = fresh.split("\n"), b = sec.split("\n");
        let i = 0; while (i < a.length && a[i] === b[i]) i++;
        problems.push(`stale: the section differs from a fresh generation (first difference at line ${i + 1} of the section; run the generator)`);
      }
    }
  } else { info.full_compare = false; warnings.push("no cargo registry sources on this machine: checked the lock hash and the file's own consistency only"); }
  return { ok: problems.length === 0, problems, warnings, info };
}

// ---------- self-test: a fake registry, planted bugs
function fixture() {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-notices-"));
  const reg = path.join(d, "reg"); fs.mkdirSync(reg);
  const w = (p, c) => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, c); };
  const apache = "                                 Apache License\n                           Version 2.0, January 2004\n   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION\n" + "x".repeat(60) + "\n";
  w(path.join(d, "LICENSE"), apache);
  w(path.join(d, "Cargo.toml"), '[package]\nname = "app"\nversion = "1.0.0"\n[dependencies]\nalpha = "1"\nbeta = { version = "1", optional = true }\n[target.\'cfg(windows)\'.dependencies]\ngamma = "1"\n[dev-dependencies]\ndevonly = "1"\n[build-dependencies]\nbuildonly = "1"\n');
  const lockPkg = (n, v, deps) => `[[package]]\nname = "${n}"\nversion = "${v}"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "${crypto.createHash("sha256").update(n + v).digest("hex")}"\n` + (deps ? `dependencies = [\n${deps.map((x) => ` "${x}",`).join("\n")}\n]\n` : "") + "\n";
  const lock = '# generated\nversion = 4\n\n[[package]]\nname = "app"\nversion = "1.0.0"\ndependencies = [\n "alpha",\n "beta",\n "buildonly",\n "devonly",\n "gamma",\n]\n\n'
    + lockPkg("alpha", "1.0.0", ["delta", "buildonly"]) + lockPkg("beta", "1.0.0") + lockPkg("buildonly", "1.0.0") + lockPkg("delta", "2.0.0") + lockPkg("devonly", "1.0.0") + lockPkg("gamma", "1.0.0");
  w(path.join(d, "Cargo.lock"), lock);
  const mit = (who) => `MIT License\n\nCopyright (c) ${who}\n\n${MIT_BODY}\n`;
  w(path.join(reg, "alpha-1.0.0", "Cargo.toml"), '[package]\nname = "alpha"\nlicense = "MIT OR Apache-2.0"\nauthors = ["A One <a' + '@example.org>"]\n[dependencies]\ndelta = "2"\n[build-dependencies]\nbuildonly = "1"\n');
  w(path.join(reg, "alpha-1.0.0", "LICENSE-MIT"), mit("A One <a" + "@example.org>"));
  w(path.join(reg, "alpha-1.0.0", "LICENSE-APACHE"), apache);
  w(path.join(reg, "beta-1.0.0", "Cargo.toml"), '[package]\nname = "beta"\nlicense = "MIT"\nauthors = ["Bee"]\n');
  w(path.join(reg, "beta-1.0.0", "LICENSE"), mit("Bee"));
  w(path.join(reg, "gamma-1.0.0", "Cargo.toml"), '[package]\nname = "gamma"\nlicense = "Apache-2.0"\n');
  w(path.join(reg, "gamma-1.0.0", "src", "lib.rs"), "");
  w(path.join(reg, "delta-2.0.0", "Cargo.toml"), '[package]\nname = "delta"\nlicense = "MIT"\nauthors = [\n "Dee",\n "Dum",\n]\n');
  w(path.join(reg, "delta-2.0.0", "LICENSE-MIT"), mit("Dee and Dum"));
  for (const n of ["buildonly", "devonly"]) { w(path.join(reg, `${n}-1.0.0`, "Cargo.toml"), `[package]\nname = "${n}"\nlicense = "MIT"\n`); w(path.join(reg, `${n}-1.0.0`, "LICENSE"), mit("Nobody " + n)); }
  return { dir: d, reg, opts: { root: d, registries: [reg] }, w };
}
function selfTest() {
  const assert = require("assert");
  const f = fixture();
  const out = generate(f.opts);
  const a = out.analysis;
  assert.deepStrictEqual(a.rows.map((r) => r.name), ["alpha", "beta", "delta", "gamma"], "dev/build-only crates must be left out");
  assert.strictEqual(a.rows.find((r) => r.name === "gamma").synthesized, "Apache-2.0");
  assert.ok(!new RegExp("a" + "@example\.org").test(out.section), "e-mail must be redacted");
  fs.writeFileSync(out.path, "HAND-WRITTEN TOP\n");
  fs.writeFileSync(out.path, generate(f.opts).file);
  assert.ok(fs.readFileSync(out.path, "utf8").startsWith("HAND-WRITTEN TOP\n"), "hand-written part kept");
  assert.strictEqual(check(f.opts).ok, true, "fresh file must pass");
  // planted bug 1: a crate without any text (the file of beta removed, licence unknown)
  fs.writeFileSync(path.join(f.reg, "beta-1.0.0", "Cargo.toml"), '[package]\nname = "beta"\nlicense = "Weird-1.0"\n');
  fs.unlinkSync(path.join(f.reg, "beta-1.0.0", "LICENSE"));
  const g2 = generate(f.opts);
  assert.ok(g2.analysis.rows.find((r) => r.name === "beta").gap, "beta has a gap");
  fs.writeFileSync(g2.path, g2.file);
  const c1 = check(f.opts);
  assert.strictEqual(c1.ok, false); assert.ok(c1.problems.some((p) => /beta 1\.0\.0: no licence text/.test(p)));
  fs.rmSync(f.dir, { recursive: true, force: true });
  return true;
}

module.exports = { parseLock, parseManifest, lockHash, usedReading, analyse, render, splice, generate, check, sectionOf, selfTest, fixture, BEGIN, END, KNOWN_GAPS };

if (require.main === module) {
  const argv = process.argv.slice(2);
  const val = (k) => { const i = argv.indexOf("--" + k); return i >= 0 ? argv[i + 1] : null; };
  const all = (k) => argv.reduce((acc, x, i) => (x === "--" + k && argv[i + 1] ? acc.concat(argv[i + 1]) : acc), []);
  if (argv.includes("--self-test")) { selfTest(); console.log("self-test ok"); process.exit(0); }
  const opts = { root: path.resolve(val("root") || path.join(__dirname, "..")), notices: val("notices"), registries: all("registry"), extraSrc: all("extra-src"), strict: argv.includes("--strict") };
  if (argv.includes("--check")) {
    const r = check(opts);
    for (const w of r.warnings) console.log("warning: " + w);
    for (const p of r.problems) console.log("FAIL: " + p);
    console.log(`crates ${r.info.crates || 0}, distinct texts ${r.info.distinct_texts || 0}, known gaps ${r.info.known_gaps || 0}, full compare ${r.info.full_compare ? "yes" : "no"}: ${r.ok ? "OK" : "FAILED"}`);
    process.exit(r.ok ? 0 : 1);
  }
  const g = generate(opts);
  fs.writeFileSync(g.path, g.file);
  const a = g.analysis;
  const kinds = {};
  for (const x of a.glist) for (const k of x.g.kinds) kinds[k] = (kinds[k] || 0) + 1;
  console.log(`wrote ${path.basename(g.path)}: ${a.rows.length} crates (${a.nonShippedCount} of the lock left out: dev/build only), ${a.glist.length} distinct texts, ${a.rows.filter((r) => r.gap).length} gaps, ${a.rows.filter((r) => r.synthesized).length} standard texts, ${a.redacted} e-mails omitted, ${Buffer.byteLength(g.file)} bytes`);
  console.log("text kinds: " + JSON.stringify(kinds));
  for (const r of a.rows.filter((r) => r.gap)) console.log(`gap: ${r.name} ${r.version}: ${r.gap}`);
  for (const r of a.rows.filter((r) => r.note.length)) console.log(`note: ${r.name} ${r.version}: ${r.note.join("; ")}`);
}
