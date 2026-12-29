// node --test tools/gen-third-party-notices.test.js   (no cargo: a fake registry and a fake Cargo.lock in a temp folder)
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const G = require("./gen-third-party-notices.js");

function fresh() {
  const f = G.fixture();
  const out = G.generate(f.opts);
  fs.writeFileSync(out.path, "HAND-WRITTEN TOP\nkeep me\n");
  fs.writeFileSync(out.path, G.generate(f.opts).file);
  f.notices = out.path;
  f.done = () => fs.rmSync(f.dir, { recursive: true, force: true });
  return f;
}
const regenerate = (f) => { const g = G.generate(f.opts); fs.writeFileSync(g.path, g.file); };

test("the built-in self-test passes", () => { G.selfTest(); });

test("a fresh file passes, the output is deterministic and the hand-written part is kept", () => {
  const f = fresh();
  try {
    const a = fs.readFileSync(f.notices, "utf8");
    assert.ok(a.startsWith("HAND-WRITTEN TOP\nkeep me\n"));
    regenerate(f);
    assert.strictEqual(fs.readFileSync(f.notices, "utf8"), a, "second run must be byte-identical");
    const r = G.check(f.opts);
    assert.strictEqual(r.ok, true, r.problems.join("; "));
    assert.strictEqual(r.info.full_compare, true);
  } finally { f.done(); }
});

test("only shipped crates are listed (dev and build dependencies are left out), every crate is named under its text", () => {
  const f = fresh();
  try {
    const t = fs.readFileSync(f.notices, "utf8");
    for (const n of ["alpha 1.0.0", "beta 1.0.0", "delta 2.0.0", "gamma 1.0.0"]) assert.ok(t.includes("- " + n + " |"), n);
    assert.ok(!/devonly|buildonly/.test(t), "dev/build-only crates must not appear");
    assert.ok(!new RegExp("a" + "@example\.org").test(t), "e-mail addresses are omitted");
    assert.match(t, /\[e-mail omitted\]/);
  } finally { f.done(); }
});

test("planted bug: a crate with no licence text fails the check", () => {
  const f = fresh();
  try {
    fs.writeFileSync(path.join(f.reg, "beta-1.0.0", "Cargo.toml"), '[package]\nname = "beta"\nlicense = "Weird-1.0"\n');
    fs.unlinkSync(path.join(f.reg, "beta-1.0.0", "LICENSE"));
    regenerate(f);
    const r = G.check(f.opts);
    assert.strictEqual(r.ok, false);
    assert.ok(r.problems.some((p) => /beta 1\.0\.0: no licence text/.test(p)), r.problems.join("; "));
  } finally { f.done(); }
});

test("planted bug: a stale file (Cargo.lock changed after the generation) fails, with and without the registry", () => {
  const f = fresh();
  try {
    const lp = path.join(f.dir, "Cargo.lock");
    fs.writeFileSync(lp, fs.readFileSync(lp, "utf8").replace(/checksum = "(\w)/, 'checksum = "x'));
    const withReg = G.check(f.opts);
    assert.strictEqual(withReg.ok, false);
    assert.ok(withReg.problems.some((p) => /stale/.test(p)));
    // no registry on the machine: an empty folder
    const empty = path.join(f.dir, "empty"); fs.mkdirSync(empty);
    const r2 = G.check({ root: f.dir, registries: [empty], notices: f.notices });
    assert.strictEqual(r2.ok, false);
    assert.ok(r2.problems.some((p) => /lock hash/.test(p)), r2.problems.join("; "));
  } finally { f.done(); }
});

test("planted bug: a changed licence file in the sources makes the file stale; a damaged text body fails without the registry", () => {
  const f = fresh();
  try {
    fs.appendFileSync(path.join(f.reg, "delta-2.0.0", "LICENSE-MIT"), "\nextra line\n");
    const r = G.check(f.opts);
    assert.strictEqual(r.ok, false);
    assert.ok(r.problems.some((p) => /differs from a fresh generation/.test(p)));
    regenerate(f);
    assert.strictEqual(G.check(f.opts).ok, true);
    // empty the first text body in the file itself
    const t = fs.readFileSync(f.notices, "utf8");
    const damaged = t.replace(/(\[T001\] [^\n]*\nApplies to: [^\n]*\n\n)[\s\S]*?(\n\n-{78}\n)/, "$1$2");
    assert.notStrictEqual(damaged, t);
    fs.writeFileSync(f.notices, damaged);
    const empty = path.join(f.dir, "empty"); fs.mkdirSync(empty);
    const r2 = G.check({ root: f.dir, registries: [empty], notices: f.notices });
    assert.strictEqual(r2.ok, false);
    assert.ok(r2.problems.some((p) => /T001/.test(p)), r2.problems.join("; "));
  } finally { f.done(); }
});

test("planted bug: a missing generated section fails; a known gap passes but fails with --strict", () => {
  const f = fresh();
  try {
    fs.writeFileSync(f.notices, "HAND-WRITTEN ONLY\n");
    assert.strictEqual(G.check(f.opts).ok, false);
    regenerate(f);
    // beta's sources disappear: it is not in KNOWN_GAPS, so it is a plain failure
    fs.rmSync(path.join(f.reg, "beta-1.0.0"), { recursive: true });
    regenerate(f);
    assert.strictEqual(G.check(f.opts).ok, false);
    // a crate listed in KNOWN_GAPS with no source: passes, but --strict fails
    G.KNOWN_GAPS.beta = "test";
    try {
      regenerate(f);
      assert.strictEqual(G.check(f.opts).ok, true);
      assert.strictEqual(G.check({ ...f.opts, strict: true }).ok, false);
    } finally { delete G.KNOWN_GAPS.beta; }
  } finally { f.done(); }
});

test("a crate without a licence file gets the standard text of its declared licence, marked as such", () => {
  const f = fresh();
  try {
    const t = fs.readFileSync(f.notices, "utf8");
    assert.match(t, /- gamma 1\.0\.0 \| Apache-2\.0 .*standard Apache-2\.0 text; the crate ships no licence file/);
  } finally { f.done(); }
});

test("the permissive reading drops the copyleft alternative", () => {
  assert.strictEqual(G.usedReading("MIT OR Apache-2.0 OR LGPL-2.1-or-later").text, "MIT OR Apache-2.0");
  assert.strictEqual(G.usedReading("(MIT OR Apache-2.0) AND Unicode-3.0").text, "(MIT OR Apache-2.0) AND Unicode-3.0");
  assert.strictEqual(G.usedReading("GPL-3.0-only").text, null);
});

test("Cargo.toml parsing: normal and target dependencies count, dev and build do not", () => {
  const m = G.parseManifest('[package]\nname = "x"\nlicense = "MIT"\nauthors = ["A <a@b.c>",\n "B"]\n[dependencies]\na = "1"\nb = { package = "bee", version = "1" }\n[target.\'cfg(unix)\'.dependencies]\nc = "1"\n[dependencies.d]\nversion = "1"\n[dev-dependencies]\ne = "1"\n[build-dependencies]\nf = "1"\n[lib]\nproc-macro = true\n');
  assert.deepStrictEqual([...m.deps].sort(), ["a", "b", "bee", "c", "d"]);
  assert.deepStrictEqual(m.authors, ["A <a@b.c>", "B"]);
  assert.strictEqual(m.procMacro, true);
});

// A24 (item 6): the real repository file, checked the way CI checks it: no registry (CARGO_HOME points at an empty folder), no network,
// --strict (no known gap: the four system-certs crates have their texts in the file).
function realCheck(notices, strict) {
  const empty = fs.mkdtempSync(require("os").tmpdir() + path.sep + "buriti-nocargo-");
  const old = process.env.CARGO_HOME;
  process.env.CARGO_HOME = empty;
  try { return G.check({ root: path.join(__dirname, ".."), notices, registries: [], extraSrc: [], strict }); }
  finally { if (old === undefined) delete process.env.CARGO_HOME; else process.env.CARGO_HOME = old; fs.rmSync(empty, { recursive: true, force: true }); }
}
test("the repository notices file is current for Cargo.lock and complete, with no registry (what the CI step runs)", () => {
  const real = path.join(__dirname, "..", "THIRD-PARTY-NOTICES.txt");
  const r = realCheck(real, true);
  assert.strictEqual(r.ok, true, r.problems.join("; "));
  assert.strictEqual(r.info.full_compare, false, "no registry: the lock hash and the file's own consistency only");
  assert.strictEqual(r.info.known_gaps, 0);
  const text = fs.readFileSync(real, "utf8");
  for (const c of ["core-foundation", "openssl-probe", "security-framework", "security-framework-sys"]) {
    const m = text.match(new RegExp("^- " + c + " \\S+ \\| .*\\| texts: (.*)$", "m"));
    assert.ok(m && /T\d{3}/.test(m[1]) && !/NONE/.test(m[1]), c + " has its licence texts");
  }
});
test("the CI check has teeth: a stale lock hash and a crate without text both fail it", () => {
  const real = fs.readFileSync(path.join(__dirname, "..", "THIRD-PARTY-NOTICES.txt"), "utf8");
  const tmp = fs.mkdtempSync(require("os").tmpdir() + path.sep + "buriti-notices-real-");
  try {
    const stale = path.join(tmp, "stale.txt");
    fs.writeFileSync(stale, real.replace(/lock=[0-9a-f]{64}>>>/, "lock=" + "0".repeat(64) + ">>>"));
    assert.strictEqual(realCheck(stale, true).ok, false, "a changed Cargo.lock must fail");
    const gap = path.join(tmp, "gap.txt");
    fs.writeFileSync(gap, real.replace(/^(- openssl-probe \S+ \| .*\| texts: ).*$/m, "$1NONE (KNOWN-GAP: planted)"));
    assert.strictEqual(realCheck(gap, true).ok, false, "a known gap must fail under --strict");
    assert.strictEqual(realCheck(gap, false).ok, true, "and only warn without --strict");
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
});
