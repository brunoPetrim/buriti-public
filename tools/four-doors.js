#!/usr/bin/env node
// FOUR DOORS (ROADMAP 131 a): the same question through the page, the command line, the OpenAI API and the Anthropic API of the real program.
//   node tools/four-doors.js --exe <buriti> --model <file.gguf> [--rounds 3] [--out <file.json>] [--dir <scratch folder>]
//
// Checked: the text is the same through the four (greedy); the first word and the speed are not more than 10% (plus the noise of the rounds) behind the
// page, for a new prompt, for the same prompt again and for the next turn of a conversation. The command line starts a process at every question: that cost
// is measured with `buriti ps` and taken off before the comparison. Times are of this computer, now: nothing here is a benchmark. Exit code 1 = a check failed.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const D = require("./doors-lib.js");

const DOC = Array(14).fill("The river town keeps a small market where people trade fish, bread and stories every morning.").join(" ");
const long = (tag) => [{ role: "user", content: `Case ${tag}. ${DOC} Describe the town in three sentences.` }];
const SAME = ["Name three fruits and say one thing about each.", "Explique em duas frases por que o céu é azul. Não use listas.", "Write a Python function that returns the largest of three numbers."];
const TOKENS = 40;

async function main(o) {
  const R = { exe: path.basename(o.exe), model: path.basename(o.model), rounds: o.rounds, times: {}, checks: [] };
  const check = (name, ok, detail) => { R.checks.push({ name, ok: !!ok, detail }); console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? ": " + detail : ""}`); };
  const app = await D.open({ exe: o.exe, model: o.model, base: o.dir, settings: { spec_decode: "off" } });
  try {
    await D.ask(app, "page", long("warm"), { maxTokens: 8 });
    // ---- the same text
    for (const q of SAME) {
      const t = {};
      for (const d of D.DOORS) { const a = await D.ask(app, d, [{ role: "user", content: q }], { maxTokens: TOKENS }); t[d] = a.status === 200 ? a.text : `<status ${a.status}: ${a.error}>`; }
      const odd = D.DOORS.filter((d) => t[d].trim() !== t.page.trim());
      check(`same text, "${q.slice(0, 32)}..."`, !odd.length && t.page.length > 10, odd.length ? odd.map((d) => `${d}: ${JSON.stringify(t[d].slice(0, 90))}`).join(" | ") + ` | page: ${JSON.stringify(t.page.slice(0, 90))}` : `${t.page.length} characters`);
    }
    // ---- a conversation of two turns through `chat` against the page
    {
      const q1 = "My cat is called Mimi. Answer with one short sentence.", q2 = "What is the name of my cat?";
      const c = await D.cli(app, ["chat", app.modelPath, "--json", "--temperature", "0", "--max-tokens", String(TOKENS)], { input: q1 + "\n" + q2 + "\n" });
      const said = c.out.split(/\r?\n/).filter(Boolean).map((l) => { try { return JSON.parse(l).text; } catch (_) { return null; } });
      const a1 = await D.ask(app, "page", [{ role: "user", content: q1 }], { maxTokens: TOKENS });
      const a2 = await D.ask(app, "page", [{ role: "user", content: q1 }, { role: "assistant", content: a1.text }, { role: "user", content: q2 }], { maxTokens: TOKENS });
      check("same text, conversation of two turns in `buriti chat`", c.code === 0 && said[0] === a1.text && said[1] === a2.text, c.code !== 0 ? `exit ${c.code}: ${c.err.slice(0, 200)}` : JSON.stringify(said).slice(0, 160));
    }
    // ---- times
    const T = R.times; // T[door][case] = [ms or pieces/s]
    for (const d of D.DOORS) T[d] = { first: [], again: [], turn: [], rate: [] };
    const start = [];
    for (let i = 0; i < o.rounds; i++) {
      start.push((await D.cli(app, ["ps"])).ms);
      for (let k = 0; k < D.DOORS.length; k++) {
        const d = D.DOORS[(i + k) % D.DOORS.length], m = long(`${i}${d}`);
        const a = await D.ask(app, d, m, { maxTokens: TOKENS });
        const b = await D.ask(app, d, m, { maxTokens: TOKENS });
        if (a.status !== 200 || b.status !== 200) { check(`round ${i}, ${d}`, false, a.error || b.error); continue; }
        if (a.text !== b.text) check(`round ${i}, ${d}: the same prompt again gives the same text`, false, JSON.stringify([a.text.slice(0, 80), b.text.slice(0, 80)]));
        T[d].first.push(a.first); T[d].again.push(b.first);
        // both answers have TOKENS tokens unless the model stopped before: compared through the milliseconds of the answer after its first word
        T[d].rate.push((a.rate || (TOKENS - 1) / (a.span / 1000)), (b.rate || (TOKENS - 1) / (b.span / 1000)));
        if (d !== "cli") T[d].turn.push((await D.ask(app, d, [...m, { role: "assistant", content: b.text }, { role: "user", content: "And in the evening?" }], { maxTokens: 6 })).first);
      }
    }
    R.cli_start_ms = D.median(start);
    const f = (v, n = 0) => (Number.isFinite(v) ? v.toFixed(n) : "-");
    console.log(`\ndoor       new prompt ms  same prompt ms  next turn ms  pieces/s   (medians of ${o.rounds}; a command starts and ends in ${f(R.cli_start_ms)} ms)`);
    for (const d of D.DOORS) console.log(`${d.padEnd(10)} ${f(D.median(T[d].first)).padStart(13)} ${f(D.median(T[d].again)).padStart(15)} ${f(D.median(T[d].turn)).padStart(13)} ${f(D.median(T[d].rate), 1).padStart(9)}`);
    console.log("");
    for (const d of D.DOORS.slice(1)) {
      const extra = d === "cli" ? R.cli_start_ms : 0;
      for (const [c, name] of [["first", "new prompt"], ["again", "same prompt again"], ["turn", "next turn"]]) {
        if (d === "cli" && c === "turn") continue;
        const v = D.behind(T.page[c], T[d][c], { lower: true, extra });
        // under 60 ms of difference nobody notices, and the clock of a busy computer moves that much
        const ms = D.median(T[d][c]) - extra - D.median(T.page[c]);
        check(`${d}, first word, ${name}`, !v.bad || ms < 60, `${f(v.ratio, 2)}x the page (allowed ${f(v.allowed, 2)}x, ${f(ms)} ms)`);
      }
      const s = D.behind(T.page.rate, T[d].rate, { lower: false });
      check(`${d}, speed of the answer`, !s.bad, `${f(s.ratio, 2)}x slower (allowed ${f(s.allowed, 2)}x)`);
    }
  } finally { await app.stop(); }
  R.failed = R.checks.filter((c) => !c.ok).length;
  if (o.out) fs.writeFileSync(o.out, JSON.stringify(R, null, 1));
  console.log(`\nfour doors: ${R.checks.length - R.failed} passed, ${R.failed} failed`);
  return R;
}

function options(argv) {
  const a = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
  const rounds = parseInt(a("rounds", "3"), 10);
  return { exe: a("exe", ""), model: a("model", ""), rounds: rounds >= 1 && rounds <= 20 ? rounds : 3, out: a("out", ""), dir: a("dir", path.join(os.tmpdir(), "buriti-doors-" + process.pid)) };
}

if (require.main === module) {
  const o = options(process.argv.slice(2));
  if (!fs.existsSync(o.exe) || !fs.existsSync(o.model)) { console.error("usage: node tools/four-doors.js --exe <buriti> --model <file.gguf>"); process.exit(2); }
  main({ ...o, exe: path.resolve(o.exe), model: path.resolve(o.model) }).then((r) => process.exit(r.failed ? 1 : 0), (e) => { console.error("four-doors: " + (e.stack || e)); process.exit(1); });
}
module.exports = { main, options, long };
