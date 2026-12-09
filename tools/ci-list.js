// Shared parser of the multi-item workflow_dispatch inputs (comma separated lists: models, formats, langs, suites, parts).
// One rule for every manual workflow: the word `all` (any case) anywhere in the list means "every known item", `none` (any case, alone)
// means "nothing" where the input allows it, an empty value means the default. The known set always comes from the caller (one source of
// truth next to the code that runs the items); this file keeps no list of its own. No I/O except `langsOfInterface`, which reads web/i18n.js as text.
"use strict";
const fs = require("fs");
const path = require("path");

// "a, b,c d" -> ["a","b","c","d"] (commas and white space both separate, like the original parsers of ci-models.js)
const split = (s, re = /[,\s]+/) => String(s == null ? "" : s).split(re).map((x) => x.trim()).filter(Boolean);
const isWord = (x, w) => String(x).toLowerCase() === w;

// expandList(raw, { all, def, noneOk, re }) -> { items, all, none }
//   all:    array of every known item (what `all` expands to)
//   def:    array used when the value is empty (default: [])
//   noneOk: `none` alone gives an empty list (default false: then "none" is an ordinary, probably unknown, item)
//   items:  de-duplicated, in order; with `all` the known set comes first and the other named items follow (so `all,extra` keeps `extra`
//           for the caller to validate, as before: an explicit name is never dropped silently)
function expandList(raw, o = {}) {
  const toks = split(raw, o.re);
  const known = o.all || [];
  if (toks.length === 0) return { items: [...new Set(o.def || [])], all: false, none: false };
  if (o.noneOk && toks.length === 1 && isWord(toks[0], "none")) return { items: [], all: false, none: true };
  const hasAll = toks.some((t) => isWord(t, "all"));
  const named = toks.filter((t) => !isWord(t, "all"));
  return { items: [...new Set(hasAll ? [...known, ...named] : named)], all: hasAll, none: false };
}

// every interface language code of the app, read as text from the `const LANG_NAMES = {...}` block of web/i18n.js (nothing is evaluated)
function langsOfInterface(src) {
  if (src == null) { const p = path.join(__dirname, "..", "web", "i18n.js"); src = fs.existsSync(p) ? fs.readFileSync(p, "utf8") : ""; }
  const m = /const LANG_NAMES = \{([\s\S]*?)\n\};/.exec(src);
  if (!m) return [];
  const codes = [];
  for (const x of m[1].matchAll(/(?:^|[,{\s])(?:"([A-Za-z-]+)"|([A-Za-z]+))\s*:\s*"/g)) codes.push(x[1] || x[2]);
  return codes;
}

module.exports = { split, expandList, langsOfInterface };
