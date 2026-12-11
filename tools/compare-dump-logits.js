// Compares two outputs of `cargo test dump_logits -- --ignored --nocapture` (lines `IDS ...` and `TOP <id> <logprob>`), e.g. the normal path
// and the BURITI_FLOAT_ACT=1 path (D39 noise floor 0.03 to 0.1 for the activation quantization), or one engine against another.
// Usage: node tools/compare-dump-logits.js a.txt b.txt   (prints max |dlogprob| over the shared top-20 ids, whether the top-10 order is equal)
const fs = require("fs");
function parse(f) {
  // the output of cargo test may carry other tests (dump_logits_multi) and "test ... " prefixes: keep what follows the last "tests::dump_logits ... "
  let t = fs.readFileSync(f, "utf8").split(String.fromCharCode(0)).join("");
  const i = t.lastIndexOf("tests::dump_logits ... ");
  if (i >= 0) t = t.slice(i);
  const m = /IDS (\S+)/.exec(t);
  const top = t.split(/\r?\n/).map((l) => /^TOP (\d+) (-?[\d.]+)$/.exec(l)).filter(Boolean).map((x) => [Number(x[1]), Number(x[2])]);
  return { ids: m ? m[1] : "", top };
}
const [a, b] = [parse(process.argv[2]), parse(process.argv[3])];
if (a.ids !== b.ids) console.log("WARNING: the prompt ids differ");
const mb = new Map(b.top);
let max = 0, n = 0;
for (const [id, lp] of a.top) if (mb.has(id)) { max = Math.max(max, Math.abs(lp - mb.get(id))); n++; }
const o10 = (x) => x.top.slice(0, 10).map((p) => p[0]).join(",");
const s10 = (x) => x.top.slice(0, 10).map((p) => p[0]).sort((p, q) => p - q).join(",");
console.log(`shared ids ${n}/${a.top.length}, max |dlogprob| ${max.toFixed(5)}, argmax equal ${a.top[0][0] === b.top[0][0]}, top-10 same set ${s10(a) === s10(b)}, top-10 same order ${o10(a) === o10(b)}`);
