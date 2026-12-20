// Proves that src/native/encoder/unicode_tables.rs is exactly what tools/gen-unicode-tables.js generates (regenerating gives the same
// bytes) and spot-checks the tables against the Unicode data of node. Planted bug: BURITI_PLANT_A24_UTAB=1 flips one byte of the
// file text before the comparison (the test must fail).
"use strict";
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");

const root = path.join(__dirname, "..");
const file = path.join(root, "src", "native", "encoder", "unicode_tables.rs");
let have = fs.readFileSync(file, "utf8");
if (process.env.BURITI_PLANT_A24_UTAB === "1") have = have.replace("0x00C0", "0x00C1");

const want = execFileSync(process.execPath, [path.join(__dirname, "gen-unicode-tables.js"), "--print"], { encoding: "utf8", maxBuffer: 64 << 20 });
let fails = 0;
function check(ok, msg) {
  if (!ok) { fails++; console.error("FAIL: " + msg); }
}
if (have !== want && have.replace(/^[^\n]*Unicode [0-9.]+ data[^\n]*\n/, "") === want.replace(/^[^\n]*Unicode [0-9.]+ data[^\n]*\n/, "")) {
  // only the version line differs: node was updated; regenerate with the new node
  console.error("note: only the Unicode version differs (" + process.versions.unicode + "); regenerate the table");
}
check(have === want, "unicode_tables.rs is not what gen-unicode-tables.js generates");
check(!have.includes("\r"), "the generated file has LF line endings");

// spot checks of the generated text against node's own data
check(/\(0x1EC7, 0x0065\)/.test(have), "the first code point of the NFD of U+1EC7 is e");
check(/\(0x304C, 0x304B\)/.test(have), "kana with a voicing mark is in the table");
check("\u1ec7".normalize("NFD") === "e\u0323\u0302", "node data sanity");
check(/\(0x0300, 0x036F\)/.test(have), "the combining diacritics block is a Mn range");
check(/\(0x2010, 0x2027\)/.test(have), "General Punctuation dashes to bullets are P* (Cf marks 200B..200F are not in it)");
console.log(fails === 0 ? "gen-unicode-tables: OK" : "gen-unicode-tables: " + fails + " failure(s)");
console.log("# tests 1"); // tools/plants.js counts the tests that ran
process.exit(fails === 0 ? 0 : 1);
