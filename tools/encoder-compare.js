// Compares the dumps of the own engine (the `dump_encoder` test) with a llama-server that the LEAD started by hand on 127.0.0.1.
// This script only sends HTTP requests to that loopback server; it executes nothing else.
//
//   node tools/encoder-compare.js tokens --mine out-tokens.json --server http://127.0.0.1:8499
//   node tools/encoder-compare.js embed  --mine out-embed.json  --server http://127.0.0.1:8499 [--min-cos 0.9999]
//   node tools/encoder-compare.js rank   --mine out-rank.json   --server http://127.0.0.1:8499 [--rel 1e-3]
//
// tokens: /tokenize with add_special=true, parse_special=false (Buriti never parses special tokens in user text); every id equal.
// embed : /v1/embeddings, one request per text; cosine against our L2-normalised vector.
// rank  : /rerank, one request per pair (so usage.prompt_tokens is the token count of that pair); compares the token count, the
//         score as a raw logit and as a probability (the server's `relevance_score` scale is not documented), and the ranking
//         of the documents of each query. Exit code 0 only if everything passes.
"use strict";
const fs = require("fs");

const args = process.argv.slice(2);
const mode = args[0];
const opt = (n, d) => { const i = args.indexOf("--" + n); return i > 0 ? args[i + 1] : d; };
const server = opt("server", "");
const mine = JSON.parse(fs.readFileSync(opt("mine", ""), "utf8"));
if (!/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(server)) { console.error("--server must be http://127.0.0.1:<port>"); process.exit(2); }

async function post(path, body) {
  const r = await fetch(server + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const t = await r.text();
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status} ${t.slice(0, 300)}`);
  return JSON.parse(t);
}
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y); };
const show = (s) => JSON.stringify(s).slice(0, 70);

(async () => {
  let fail = 0;
  if (mode === "tokens") {
    for (const m of mine) {
      const r = await post("/tokenize", { content: m.text, add_special: true, parse_special: false });
      const same = r.tokens.length === m.ids.length && r.tokens.every((t, i) => t === m.ids[i]);
      if (!same) { fail++; console.log("DIFF", show(m.text), "\n  mine ", m.ids.slice(0, 40).join(" "), "\n  llama", r.tokens.slice(0, 40).join(" "), `(${m.ids.length} vs ${r.tokens.length} ids)`); }
    }
    console.log(`tokens: ${mine.length - fail}/${mine.length} identical`);
  } else if (mode === "embed") {
    const minCos = parseFloat(opt("min-cos", "0.9999"));
    let worst = 1, sum = 0;
    for (const m of mine) {
      const r = await post("/v1/embeddings", { input: m.text });
      const v = r.data[0].embedding;
      if (v.length !== m.vector.length) { fail++; console.log("DIM", show(m.text), v.length, m.vector.length); continue; }
      const c = cos(v, m.vector);
      worst = Math.min(worst, c); sum += c;
      const tok = r.usage && r.usage.prompt_tokens;
      const flag = c >= minCos && (tok === undefined || tok === m.n_tokens) ? "ok " : "BAD";
      if (flag === "BAD") fail++;
      console.log(flag, c.toFixed(6), `tokens mine ${m.n_tokens} llama ${tok}`, show(m.text));
    }
    console.log(`embed: ${mine.length - fail}/${mine.length} pass (cosine >= ${minCos} and equal token count), worst cosine ${worst.toFixed(6)}, mean ${(sum / mine.length).toFixed(6)}`);
  } else if (mode === "rank") {
    const rel = parseFloat(opt("rel", "1e-3"));
    const rows = [];
    for (const m of mine) {
      const r = await post("/rerank", { query: m.q, documents: [m.d] });
      const s = r.results[0].relevance_score;
      const tok = r.usage && r.usage.prompt_tokens;
      rows.push({ m, s, tok });
    }
    const err = (a, b) => Math.abs(a - b) / Math.max(1e-6, Math.abs(b));
    const asLogit = rows.every((x) => err(x.m.logit, x.s) <= rel), asProb = rows.every((x) => err(x.m.score, x.s) <= rel);
    console.log(`server scale: ${asLogit ? "raw logit (matches ours)" : asProb ? "probability (matches our sigmoid)" : "NEITHER matches within " + rel}`);
    for (const x of rows) {
      const e = Math.min(err(x.m.logit, x.s), err(x.m.score, x.s));
      const ok = e <= rel && (x.tok === undefined || x.tok === x.m.n_tokens);
      if (!ok) fail++;
      console.log(ok ? "ok " : "BAD", `mine logit ${x.m.logit.toFixed(5)} score ${x.m.score.toFixed(6)} | llama ${x.s}`, `| tokens ${x.m.n_tokens} vs ${x.tok}`, "|", show(x.m.q), "->", show(x.m.d));
    }
    // ranking per query
    const byQ = {};
    for (const x of rows) (byQ[x.m.q] ||= []).push(x);
    for (const [q, xs] of Object.entries(byQ)) {
      const a = [...xs].sort((u, v) => v.m.logit - u.m.logit).map((x) => x.m.d), b = [...xs].sort((u, v) => v.s - u.s).map((x) => x.m.d);
      const same = a.every((d, i) => d === b[i]);
      if (!same) fail++;
      console.log(same ? "rank ok " : "rank BAD", show(q));
    }
    console.log(`rank: ${fail === 0 ? "all pass" : fail + " failures"} (relative tolerance ${rel})`);
  } else {
    console.error("mode: tokens | embed | rank");
    process.exit(2);
  }
  process.exit(fail ? 1 : 0);
})().catch((e) => { console.error(e.message); process.exit(2); });
