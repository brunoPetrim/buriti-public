// node --test tools/ci-cli.test.js  (m31, validate-cli): the key tables and the scenarios of the line editor proved against a port of
// src/cli/lineedit.rs, the scenario file that tools/ci-cli-pty.py reads, the static rules of that Python script (standard library only,
// no secret printed raw), the section `cli` of the CI report through the real buildReport, and the static rules of validate-cli.yml.
// What this CANNOT prove: that the pseudo-terminal driver runs (Python has no `pty` on Windows; the first CI run is that test).
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const C = require("./ci-cli.js");
const R = require("./ci-report.js");

const rd = (p) => fs.readFileSync(path.join(__dirname, "..", p), "utf8").replace(/\r\n/g, "\n");
const fileNow = () => JSON.parse(JSON.stringify(C.buildScenarioFile()));

test("the committed scenario file is exactly what `node tools/ci-cli.js write` writes", () => {
  const cur = fs.readFileSync(path.join(__dirname, "ci-cli-scenarios.json"), "utf8").replace(/\r\n/g, "\n");
  assert.strictEqual(cur, JSON.stringify(C.buildScenarioFile(), null, 1) + "\n");
});

test("every scenario agrees with the port of the editor (screens, cursor columns, stored lines, paste line counts)", () => {
  assert.deepStrictEqual(C.verifyScenarios(fileNow()), []);
});

test("the check has teeth: a wrong cursor, a wrong stored line, a wrong hex and a wrong paste count are all reported", () => {
  let f = fileNow();
  f.scenarios.find((s) => s.id === "left-bksp-del-right").steps[0].screen.cursor = 3;
  assert.ok(C.verifyScenarios(f).some((p) => /left-bksp-del-right.*port shows/.test(p)));
  f = fileNow();
  f.scenarios.find((s) => s.id === "typing").stored = ["e1 hellO"];
  assert.ok(C.verifyScenarios(f).some((p) => /typing.*stores/.test(p)));
  f = fileNow();
  f.scenarios.find((s) => s.id === "home-end").steps[0].send[1] = "1b5b43"; // Right instead of Home
  assert.ok(C.verifyScenarios(f).some((p) => /hex differs/.test(p)));
  f = fileNow();
  f.scenarios.find((s) => s.id === "paste-4-lines-crlf").submits = 5;
  assert.ok(C.verifyScenarios(f).some((p) => /paste submitted 4/.test(p)));
  f = fileNow();
  f.scenarios.find((s) => s.id === "space-not-stored").stored = [" e17 hidden"];
  assert.ok(C.verifyScenarios(f).some((p) => /space-not-stored/.test(p)));
});

test("a bug planted in the port is caught by the declared expectations (Ctrl+W that stops at the first space, Up that forgets the draft)", () => {
  const killWord = C.Editor.prototype.apply;
  try {
    C.Editor.prototype.apply = function (key) {
      if (key.k === "KillWord") { const i = this.buf.lastIndexOf(" ", this.cur - 1); this.buf.splice(i + 1, this.cur - i - 1); this.cur = i + 1; return "Redraw"; }
      return killWord.call(this, key);
    };
    assert.ok(C.verifyScenarios(fileNow()).some((p) => /ctrl-w/.test(p)));
  } finally { C.Editor.prototype.apply = killWord; }
  try {
    C.Editor.prototype.apply = function (key) {
      const r = killWord.call(this, key);
      if (key.k === "Up") this.draft = []; // forgets the draft
      return r;
    };
    assert.ok(C.verifyScenarios(fileNow()).some((p) => /history-draft/.test(p)));
  } finally { C.Editor.prototype.apply = killWord; }
  assert.deepStrictEqual(C.verifyScenarios(fileNow()), []);
});

test("Ctrl+C sessions (D222): the port gives the screens, hint counts and exits that the scenario file declares", () => {
  assert.deepStrictEqual(C.verifyCtrlC(fileNow()), []);
  const f = fileNow();
  assert.strictEqual(f.exit_hint, "(press Ctrl+C again, or Ctrl+D, to exit)");
  assert.strictEqual(f.quit_status, 130);
  assert.deepStrictEqual(f.ctrl_c.map((s) => s.id), ["ctrl-c-draft", "ctrl-c-empty", "ctrl-c-twice", "ctrl-c-key-between", "ctrl-c-line-between", "ctrl-c-draft-then-twice"]);
  assert.ok(f.ctrl_c.every((s) => s.steps.some((x) => x.send.includes("03") || x.tokens.includes("C-c"))));
});

test("Ctrl+C sessions have teeth: a wrong hint count, a wrong exit, a wrong screen and a port that keeps the dropped line are all reported", () => {
  let f = fileNow();
  f.ctrl_c.find((s) => s.id === "ctrl-c-empty").steps[0].hints = 0; // "no hint on an empty line"
  assert.ok(C.verifyCtrlC(f).some((p) => /ctrl-c-empty.*hint/.test(p)));
  f = fileNow();
  f.ctrl_c.find((s) => s.id === "ctrl-c-twice").steps[1].ends = false; // "a second Ctrl+C does not leave"
  assert.ok(C.verifyCtrlC(f).some((p) => /ctrl-c-twice.*left/.test(p)));
  f = fileNow();
  f.ctrl_c.find((s) => s.id === "ctrl-c-key-between").steps[3].ends = true; // "a key between does not disarm" (the port would have to leave)
  assert.ok(C.verifyCtrlC(f).some((p) => /ctrl-c-key-between/.test(p)));
  f = fileNow();
  f.ctrl_c.find((s) => s.id === "ctrl-c-draft").steps[1].screen.text = "e24 partial"; // "Ctrl+C keeps the line"
  assert.ok(C.verifyCtrlC(f).some((p) => /ctrl-c-draft.*port shows/.test(p)));
  const discard = C.Editor.prototype.discard;
  try {
    C.Editor.prototype.discard = function () {}; // planted: the line is kept
    assert.ok(C.verifyCtrlC(fileNow()).some((p) => /ctrl-c-draft/.test(p)));
  } finally { C.Editor.prototype.discard = discard; }
  assert.deepStrictEqual(C.verifyCtrlC(fileNow()), []);
});

test("decoder: the bytes of the keys are the ones lineedit.rs decodes (same cases as the Rust tests)", () => {
  const keys = (...chunks) => { const d = new C.Decoder(); return chunks.flatMap((c) => d.feed([...Buffer.from(c, "latin1")]).map((k) => k.k + (k.c ? ":" + k.c : ""))); };
  assert.deepStrictEqual(keys("\x7f\x08\x03\x04"), ["Backspace", "Backspace", "Interrupt", "Eof"]);
  assert.deepStrictEqual(keys("\x1b[A\x1b[B\x1b[C\x1b[D\x1b[H\x1b[F\x1b[3~\x1b[1~\x1b[4~\x1bOA"), ["Up", "Down", "Right", "Left", "Home", "End", "Delete", "Home", "End", "Up"]);
  assert.deepStrictEqual(keys("\x1b[1;5C"), ["WordRight"]);
  assert.deepStrictEqual(keys("\x1b[1;5A\x1b[1;2C"), ["Other", "Other"]);
  assert.deepStrictEqual(keys("a\r\nb\n\r"), ["Char:a", "Enter", "Char:b", "Enter", "Enter"]);
  assert.deepStrictEqual(keys("\x1b", "[D"), ["Left"], "an escape cut between two writes is kept for the next one");
  assert.deepStrictEqual(keys("\xc3", "\xa7"), ["Char:ç"]);
});

test("storable: the rules of lineedit::storable (space, key, bearer, config set secret, long, multi-line)", () => {
  const key = "buriti-" + "ab".repeat(16);
  assert.strictEqual(C.storable("list", key), true);
  assert.strictEqual(C.storable(" list", key), false);
  assert.strictEqual(C.storable("pull " + key, key), false);
  assert.strictEqual(C.storable("pull " + key, null), true, "without the secret the line looks harmless");
  assert.strictEqual(C.storable("key", key), false);
  assert.strictEqual(C.storable("curl -H 'Authorization: Bearer xyz'", key), false);
  assert.strictEqual(C.storable("config set proxy http://u:p@host:3128", key), false);
  assert.strictEqual(C.storable("config set threads 4", key), true);
  assert.strictEqual(C.storable("x".repeat(4097), key), false);
  assert.strictEqual(C.storable("a\nb", key), false);
  assert.deepStrictEqual(C.remember(["a"], "a", null), ["a"]);
  const big = Array.from({ length: 500 }, (_, i) => "l" + i);
  const after = C.remember(big, "new", null);
  assert.strictEqual(after.length, 500);
  assert.strictEqual(after[0], "l1");
  assert.strictEqual(after[499], "new");
});

test("the scenario file does not contain the API key: only the placeholder travels", () => {
  const f = fileNow();
  const text = JSON.stringify(f);
  assert.ok(text.includes(C.KEY_PLACEHOLDER));
  assert.ok(!/buriti-[0-9a-f]{32,}/.test(text));
});

// ---------------------------------------------------------------------------------------------------- the Python script, as text
const py = rd("tools/ci-cli-pty.py");
const pyMain = py.replace(/FAKE_EDITOR = r'''[\s\S]*?'''/, "FAKE_EDITOR = ''");
const STDLIB = new Set(["argparse", "codecs", "hashlib", "json", "os", "platform", "re", "select", "shutil", "signal", "socket", "stat", "struct", "subprocess", "sys", "tempfile", "time", "pty", "fcntl", "termios", "tty", "unicodedata"]);

test("ci-cli-pty.py imports only the Python standard library (no pexpect, no pip)", () => {
  const mods = new Set();
  for (const m of py.matchAll(/^\s*import ([A-Za-z0-9_.]+)/gm)) mods.add(m[1].split(".")[0]);
  for (const m of py.matchAll(/^\s*from ([A-Za-z0-9_.]+) import/gm)) mods.add(m[1].split(".")[0]);
  const odd = [...mods].filter((m) => !STDLIB.has(m));
  assert.deepStrictEqual(odd, []);
  assert.ok(mods.has("pty") && mods.has("termios") && mods.has("select") && mods.has("os"));
});

test("ci-cli-pty.py: the pty module is imported only inside functions (the file must be importable where `pty` does not exist)", () => {
  assert.ok(!/^import pty|^import termios|^import fcntl/m.test(py), "no top-level import of a POSIX-only module");
});

test("ci-cli-pty.py: it never runs a program other than the one under test (the release program, the python of the self test)", () => {
  const spawns = [...py.matchAll(/subprocess\.(?:run|Popen|call|check_output)\(\s*([^,\n]+)/g)].map((m) => m[1].trim());
  assert.ok(spawns.length >= 2);
  for (const s of spawns) assert.match(s, /^(\[self\.bin\]|\[self\.bin\] \+ argv)/, "only the program under test is spawned: " + s);
  assert.ok(!/os\.system|shell=True|llama|curl|wget/.test(py.replace(/llama\.cpp is NOT|llama\.cpp/g, "")));
});

test("ci-cli-pty.py: it kills only the process it started, never by name", () => {
  assert.ok(!/pkill|killall|taskkill/.test(py));
  const kills = [...pyMain.matchAll(/os\.kill\(([^,]+),/g)].map((m) => m[1].trim());
  assert.ok(kills.length >= 1 && kills.every((k) => k === "self.pid"), "kills: " + kills.join(","));
});

test("ci-cli-pty.py: the key is redacted by Report.log and Report.step and the log of what is sent shows the placeholder, not the key", () => {
  assert.match(py, /def log\(self, msg\):\n\s+sys\.stdout\.write\(redact\(str\(msg\), self\.secrets\)/);
  assert.match(py, /detail = redact\(str\(detail\), self\.secrets\)/);
  assert.match(py, /rep\.secrets\.append\(lab\.key\)/);
  assert.match(py, /rep\.log\("    send %s" % \(tok if len\(tok\) < 90/);
});

test("ci-cli-pty.py: a pty step has a timeout and the failures print the last 2 KB of the terminal", () => {
  assert.match(py, /def tail_report\(sess, secrets, mark=0, limit=2048\)/);
  assert.ok((py.match(/wait_for\(/g) || []).length >= 20);
});

// ---------------------------------------------------------------------------------------------------- the report section
const cliFile = () => ({
  schema: "buriti-cli/1", platform: "linux", arch: "x86_64", python: "3.12.3", binary: "target/release/buriti", model: { id: "qwen2.5-0.5b", size: 491400032 },
  summary: { passed: 2, failed: 1, skipped: 1 },
  sections: {
    editor: { what: "keys", steps: [{ name: "typing", ok: true, ms: 120 }, { name: "ctrl-c", ok: false, detail: "expected a signal, got exit 0" }, { name: "x", ok: null, detail: "skipped" }], facts: {} },
    chat: { what: "chat", steps: [{ name: "answer", ok: true, detail: "answer (12 chars, wording NOT checked): 'Hello there.'" }], facts: { answer_chars: 12 } },
  },
  notes: ["n1"],
});
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "cli-"));

test("section cli: digest, findings and the NOT covered list", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "cli.json"), JSON.stringify(cliFile()));
  const s = C.readCli(d, { cli_validate: { exit_code: 1, seconds: 800 } });
  assert.strictEqual(s.status, "measured");
  assert.strictEqual(s.phase.status, "failed");
  assert.deepStrictEqual(s.sections.map((x) => [x.name, x.passed, x.failed, x.skipped]), [["editor", 1, 1, 1], ["chat", 1, 0, 0]]);
  assert.strictEqual(s.findings.length, 1);
  assert.match(s.findings[0].detail, /expected a signal/);
  const all = C.NOT_COVERED.join(" ");
  for (const w of ["Windows", "Windows Terminal", "wide character", "Bracketed paste", "Ctrl+Backspace", "Speed"]) assert.ok(all.includes(w), w);
  const L = [];
  C.renderMd(L, s);
  const md = L.join("\n");
  assert.match(md, /CLI and its line editor through a pseudo-terminal/);
  assert.match(md, /FAIL: ctrl-c/);
  assert.match(md, /Not covered by this workflow/);
});

test("section cli: not run, no result file, unreadable", () => {
  const d = tmp();
  assert.strictEqual(C.readCli(d, {}).status, "not run");
  assert.strictEqual(C.readCli(d, { build_release: { exit_code: 0, seconds: 1 } }).status, "no result file");
  fs.writeFileSync(path.join(d, "cli.json"), "{not json");
  assert.strictEqual(C.readCli(d, {}).status, "unreadable");
  fs.writeFileSync(path.join(d, "cli.json"), JSON.stringify({ schema: "buriti-firstrun/1" }));
  assert.match(C.readCli(d, {}).status, /unreadable \(schema/);
  const L = [];
  C.renderMd(L, C.readCli(tmp(), {}));
  assert.deepStrictEqual(L, [], "nothing is printed for a workflow that did not run it");
});

test("the single block: buildReport carries the cli section and the checksummed block accepts it; other workflows are unchanged", () => {
  const d = tmp();
  fs.writeFileSync(path.join(d, "cli.json"), JSON.stringify(cliFile()));
  fs.writeFileSync(path.join(d, "phases.tsv"), "build_release\t0\t100\ncli_selftest\t0\t3\ncli_validate\t1\t700\n");
  const rep = R.buildReport(d, {});
  assert.strictEqual(rep.cli.status, "measured");
  const { body, block } = R.renderBlock(rep);
  assert.ok(body.includes('"cli"'));
  assert.match(block, /pseudo-terminal/);
  assert.strictEqual(R.verifyBlock(block).ok, true);
  const d2 = tmp();
  fs.writeFileSync(path.join(d2, "phases.tsv"), "build\t0\t1\ntest\t0\t1\n");
  assert.strictEqual(R.buildReport(d2, {}).cli.status, "not run");
});

test("the python script writes the schema this reader expects", () => {
  assert.match(py, /SCHEMA = "buriti-cli\/1"/);
  assert.match(py, /"summary": self\.summary\(\), "sections": self\.sections, "notes": self\.notes/);
  assert.match(py, /"cli\.json"/);
});

test("A19: word moves, Tab, Ctrl+R and the layout of a wide line (the same cases as src/cli/tests_a19.rs)", () => {
  const keys = (...chunks) => { const d = new C.Decoder(); return chunks.flatMap((c) => d.feed([...Buffer.from(c, "latin1")]).map((k) => k.k)); };
  assert.deepStrictEqual(keys("\x1b[1;5D\x1b[1;5C\x1b[1;3D\x1b[1;3C\x1b[5D\x1bOd\x1bOc\x1bb\x1bf"), ["WordLeft", "WordRight", "WordLeft", "WordRight", "WordLeft", "WordLeft", "WordRight", "WordLeft", "WordRight"]);
  assert.deepStrictEqual(keys("\x1b\x7f\t\x12\x07"), ["KillWordBack", "Tab", "ReverseSearch", "Cancel"]);
  const d = new C.Decoder(); d.loneEsc = true;
  assert.deepStrictEqual(d.feed([0x1b]).map((k) => k.k), ["Esc"]);
  assert.strictEqual(C.wordLeft([..."one two"], 7), 4);
  assert.strictEqual(C.wordLeft([..."ab  "], 4), 0);
  assert.strictEqual(C.wordRight([..."one two"], 0), 3);
  assert.strictEqual(C.charCols("\u65e5"), 2);
  assert.strictEqual(C.charCols("\u00e9"), 1);
  assert.strictEqual(C.charCols("\u0301"), 0);
  assert.deepStrictEqual(C.layoutOf("> ", [..."abcdefgh"], 8, 10), { rows: ["> abcdefgh"], cursor: [1, 0] });
  assert.deepStrictEqual(C.layoutOf("> ", [..."abcdefg\u65e5"], 8, 10), { rows: ["> abcdefg", "\u65e5"], cursor: [1, 2] });
  const cc = (line) => C.complete([...line], [...line].length).candidates;
  assert.deepStrictEqual(cc("li"), ["list"]);
  assert.deepStrictEqual(cc("pull --format "), ["gguf", "mlx", "safetensors"]);
  assert.deepStrictEqual(cc("config s"), ["set"]);
  assert.ok(cc("p").includes("pull") && cc("p").includes("ps"));
  assert.ok(!cc("").includes("serve") && !cc("").includes("cli") && cc("").includes("history"));
  // the planted bug: a port that does not skip separators disagrees with the declared word-moves scenario
  const f = JSON.parse(JSON.stringify(C.buildScenarioFile()));
  assert.deepStrictEqual(C.verifyScenarios(f), []);
  const wl = f.scenarios.find((x) => x.id === "word-moves");
  wl.steps[2].screen.cursor = 8;
  assert.ok(C.verifyScenarios(f).some((x) => /word-moves/.test(x)));
});
