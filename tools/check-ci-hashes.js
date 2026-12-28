// Compares every revision and SHA-256 written in .github/workflows/validate-real.yml with the catalogs of the program
// (src/catalog_mlx.rs for MLX folders, src/catalog/data.json for GGUF files) and with tools/mlx-bf16-manifest.txt. Reads files only.
// Usage: node tools/check-ci-hashes.js [--self-test]   (exit 1 when anything differs or a hash has no source)
"use strict";
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
// read with LF: a Windows checkout has CRLF and the self-test below looks for LF text
const rd = (p) => fs.readFileSync(path.join(root, p), "utf8").replace(/\r\n/g, "\n");

function mlxCatalog(src) {
  const map = new Map(); // "repo@rev/file" -> sha
  for (const e of src.split("MlxEntry {").slice(1)) {
    const repo = (/source_repo: "([^"]+)"/.exec(e) || [])[1];
    for (const m of e.matchAll(/name: "([^"]+)", url: "https:\/\/huggingface\.co\/([^"]+?)\/resolve\/([0-9a-f]{40})\/[^"]+", size: \d+, sha256: "([0-9a-f]{64})"/g)) map.set(`${m[2]}@${m[3]}/${m[1]}`, m[4]);
    void repo;
  }
  return map;
}
function ggufCatalog(src) {
  const c = require("./catalog-data.js").lenient(src), map = new Map(); // url -> sha
  for (const m of [...c.models, ...c.mmproj, ...c.splits.flatMap((s) => s.parts)]) map.set(m.url, m.sha256);
  return map;
}
function manifest(text) {
  const rev = (/^revision ([0-9a-f]{40})\s*$/m.exec(text) || [])[1];
  const files = new Map();
  for (const l of text.split(/\r?\n/)) { const m = /^([0-9a-f]{64})\s+(\S+)\s*$/.exec(l); if (m) files.set(m[2], m[1]); }
  return { rev, files };
}

// the workflow: get_folder "<name>" "<dest>" <repo> <rev> <<'HASHES' ... HASHES ; get_file "<name>" <url> \ <sha> "<out>"
function workflowClaims(yml) {
  const claims = [];
  const L = yml.split("\n");
  for (let i = 0; i < L.length; i++) {
    let m = /get_folder\s+"[^"]*"\s+"[^"]*"\s+(\S+)\s+([0-9a-f]{40})\s+<<'HASHES'/.exec(L[i]);
    if (m) {
      for (let j = i + 1; j < L.length && L[j].trim() !== "HASHES"; j++) {
        const h = /^\s*(\S+)\s+([0-9a-f]{64})\s*$/.exec(L[j]);
        if (h) claims.push({ kind: "mlx", repo: m[1], rev: m[2], file: h[1], sha: h[2], line: j + 1 });
      }
    }
    m = /get_file\s+"[^"]*"\s+(https:\/\/huggingface\.co\/[^\s\\]+)/.exec(L[i]);
    if (m) {
      const n = /^\s*([0-9a-f]{64})\s+"/.exec(L[i + 1] || "");
      claims.push({ kind: "gguf", url: m[1], sha: n ? n[1] : null, line: i + 1 });
    }
  }
  return claims;
}

function check(yml, mlxSrc, ggufSrc, bf16Text) {
  const mlx = mlxCatalog(mlxSrc), gg = ggufCatalog(ggufSrc), bf = manifest(bf16Text);
  const problems = [];
  let ok = 0;
  const claims = workflowClaims(yml);
  for (const c of claims) {
    if (c.kind === "mlx") {
      let want = mlx.get(`${c.repo}@${c.rev}/${c.file}`);
      if (want === undefined && c.repo === "mlx-community/Qwen3-0.6B-bf16" && c.rev === bf.rev) want = bf.files.get(c.file);
      if (want === undefined) problems.push(`line ${c.line}: ${c.repo}@${c.rev}/${c.file} is in no catalog`);
      else if (want !== c.sha) problems.push(`line ${c.line}: ${c.repo}/${c.file} hash ${c.sha} differs from the catalog ${want}`);
      else ok++;
    } else {
      const want = gg.get(c.url);
      if (!c.sha) problems.push(`line ${c.line}: no hash after ${c.url}`);
      else if (want === undefined) problems.push(`line ${c.line}: ${c.url} is not in src/catalog/data.json`);
      else if (want !== c.sha) problems.push(`line ${c.line}: ${c.url} hash ${c.sha} differs from the catalog ${want}`);
      else ok++;
    }
  }
  if (claims.length === 0) problems.push("no get_folder / get_file claim found: the parser no longer matches the workflow");
  return { ok, claims: claims.length, problems };
}

function run() {
  const r = check(rd(".github/workflows/validate-real.yml"), rd("src/catalog_mlx.rs"), rd("src/catalog/data.json"), fs.existsSync(path.join(root, "tools/mlx-bf16-manifest.txt")) ? rd("tools/mlx-bf16-manifest.txt") : "");
  console.log(`${r.ok}/${r.claims} hashes of validate-real.yml match the catalogs`);
  for (const p of r.problems) console.log("PROBLEM " + p);
  // D164: the compare-llama workflows, their model list and the llama.cpp manifest (tools/check-ci-compare.js)
  let compareOk = true;
  if (fs.existsSync(path.join(root, "tools/check-ci-compare.js"))) {
    const cc = require("./check-ci-compare.js").checkCompare(require("./check-ci-compare.js").load());
    console.log(`${cc.ok} model files and compare-llama workflows checked`);
    for (const p of cc.problems) console.log("PROBLEM " + p);
    compareOk = cc.problems.length === 0;
  }
  return r.problems.length === 0 && compareOk;
}

if (require.main === module && process.argv.includes("--self-test")) {
  const assert = require("assert");
  const yml = rd(".github/workflows/validate-real.yml"), a = rd("src/catalog_mlx.rs"), b = rd("src/catalog/data.json"), c = fs.existsSync(path.join(root, "tools/mlx-bf16-manifest.txt")) ? rd("tools/mlx-bf16-manifest.txt") : "";
  assert.strictEqual(check(yml, a, b, c).problems.length, 0, "the real workflow must be clean");
  const flip = (s) => s.replace(/[0-9a-f]/, (d) => (d === "0" ? "1" : "0"));
  const i = yml.indexOf("model.safetensors 392e8d46");
  assert.ok(i > 0);
  assert.ok(check(yml.slice(0, i + 18) + flip(yml.slice(i + 18)), a, b, c).problems.length > 0, "a changed MLX hash must be caught");
  assert.ok(check(yml.replace("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a", "0".repeat(64)), a, b, c).problems.length > 0, "a changed GGUF hash must be caught");
  assert.ok(check(yml.replace("73e3e38d981303bc594367cd910ea6eb48349da8", "0".repeat(40)), a, b, c).problems.length > 0, "a changed revision must be caught");
  assert.ok(check("nothing", a, b, c).problems.length > 0, "an unparsable workflow must not pass");
  console.log("check-ci-hashes self-test: ok");
} else if (require.main === module) process.exit(run() ? 0 : 1);

module.exports = { check, workflowClaims };
