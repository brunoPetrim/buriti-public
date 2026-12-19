"use strict";
// Compares two statistics files of the same clip: one from the built-in Whisper engine (`cargo test whisper_real_stats -- --ignored`) and one
// from whisper.cpp (the same numbers of its mel and encoder output, from a debug run: see the REPORT of round a25 wh3).
// Format of both: { "mel": {n, mean, std, min, max}, "encoder": {n, mean, std, min, max} }. Usage: node tools/compare-whisper-stats.js ours.json ref.json
// Exit 0 when the mel agrees within 1e-3 (absolute) and the encoder output within 2e-2 (relative to its std); 1 otherwise. The tolerances are a
// first guess, not a measured bar (the project's bar for logits is 0.003 on an F16 file).
const fs = require("fs");

function compare(ours, ref, tol = { mel: 1e-3, enc: 2e-2 }) {
  const out = [];
  let ok = true;
  for (const [part, limit] of [["mel", tol.mel], ["encoder", tol.enc]]) {
    const a = ours[part], b = ref[part];
    if (!a || !b) { out.push(part + ": missing in one file"); ok = false; continue; }
    if (a.n !== b.n) { out.push(part + ": different sizes " + a.n + " and " + b.n); ok = false; continue; }
    for (const k of ["mean", "std", "min", "max"]) {
      const d = Math.abs(a[k] - b[k]);
      const scale = part === "encoder" ? Math.max(Math.abs(b.std), 1e-9) : 1;
      const good = d / scale <= limit;
      if (!good) ok = false;
      out.push(part + "." + k + ": ours " + a[k].toPrecision(6) + " ref " + b[k].toPrecision(6) + " diff " + d.toExponential(2) + (good ? "" : "  <-- over the limit"));
    }
  }
  return { ok, lines: out };
}

if (require.main === module) {
  const [a, b] = process.argv.slice(2);
  if (!a || !b) { console.error("usage: node tools/compare-whisper-stats.js ours.json ref.json"); process.exit(2); }
  const r = compare(JSON.parse(fs.readFileSync(a, "utf8")), JSON.parse(fs.readFileSync(b, "utf8")));
  console.log(r.lines.join("\n"));
  process.exit(r.ok ? 0 : 1);
}
module.exports = { compare };
