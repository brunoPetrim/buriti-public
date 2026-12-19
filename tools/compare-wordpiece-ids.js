#!/usr/bin/env node
// Compares the WordPiece ids of Buriti with a running llama-server (`/tokenize`) on a BERT embedder GGUF (ROADMAP item 12, step 4).
// It only talks HTTP to the loopback server the LEAD started; it starts nothing. Usage:
//   node tools/compare-wordpiece-ids.js <port> <dump.json> [texts.json]
// <dump.json> is the output of `dump_encoder` with BURITI_TEST_MODE=tokens ([{text, ids}]). The default texts are
// tools/fixtures/wordpiece-texts.json (accents of Latin, Greek, Cyrillic and Vietnamese, CJK, kana, punctuation, symbols, control
// characters, the 100 and 101 character words). Exit code 0 only when every text gives identical ids.
"use strict";
const fs = require("fs");
const path = require("path");
const http = require("http");

const [port, dumpFile, textsFile] = process.argv.slice(2);
if (!port || !dumpFile) {
  console.error("usage: node tools/compare-wordpiece-ids.js <port> <dump.json> [texts.json]");
  process.exit(2);
}
const dump = JSON.parse(fs.readFileSync(dumpFile, "utf8"));
const texts = JSON.parse(fs.readFileSync(textsFile || path.join(__dirname, "fixtures", "wordpiece-texts.json"), "utf8"));

function tokenize(text) {
  return new Promise((resolve, reject) => {
    const body = JSON.stringify({ content: text, add_special: true, parse_special: false });
    const req = http.request({ host: "127.0.0.1", port: Number(port), path: "/tokenize", method: "POST", headers: { "content-type": "application/json", "content-length": Buffer.byteLength(body) } }, (res) => {
      let d = "";
      res.on("data", (c) => (d += c));
      res.on("end", () => { try { resolve(JSON.parse(d).tokens); } catch (e) { reject(new Error("bad answer: " + d.slice(0, 200))); } });
    });
    req.on("error", reject);
    req.end(body);
  });
}

(async () => {
  let bad = 0;
  for (const text of texts) {
    const mine = (dump.find((r) => r.text === text) || {}).ids;
    const theirs = await tokenize(text);
    const same = mine && JSON.stringify(mine) === JSON.stringify(theirs);
    if (!same) {
      bad++;
      console.log("DIFFERENT for " + JSON.stringify(text.length > 60 ? text.slice(0, 60) + "..." : text));
      console.log("  buriti    " + JSON.stringify(mine));
      console.log("  llama.cpp " + JSON.stringify(theirs));
    }
  }
  console.log(bad === 0 ? "all " + texts.length + " texts give identical ids" : bad + " of " + texts.length + " texts differ");
  process.exit(bad === 0 ? 0 : 1);
})().catch((e) => { console.error(e.message); process.exit(2); });
