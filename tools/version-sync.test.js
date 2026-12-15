// The version lives in Cargo.toml and Cargo.lock (they must agree: CI builds with --locked) and, since 2026-12-15, also in the public site: a bold
// "vX.Y.Z" next to the "Build from source" button (`id="site-version"` in buriti-public/index.html, and in the 33 generated pages).
// Run from anywhere:  node tools/version-sync.test.js   (the site folder is ../buriti-public next to this repository, or BURITI_PUBLIC_DIR)
// Exit code 1 when something disagrees. A missing site folder is a note, not a failure (the private repository can be checked out alone).
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const read = (f) => fs.readFileSync(f, "utf8").replace(/\r\n/g, "\n");
let problems = 0;
const bad = (m) => { console.log("FAIL:", m); problems++; };

const toml = read(path.join(root, "Cargo.toml")).match(/^version = "([^"]+)"$/m);
const lock = read(path.join(root, "Cargo.lock")).match(/name = "buriti"\nversion = "([^"]+)"/);
if (!toml) bad("no version in Cargo.toml");
if (!lock) bad("no buriti package in Cargo.lock");
if (toml && lock && toml[1] !== lock[1]) bad(`Cargo.toml says ${toml[1]} and Cargo.lock says ${lock[1]}`);
const version = toml && toml[1];
console.log("Cargo version:", version);

const pub = process.env.BURITI_PUBLIC_DIR || path.join(root, "..", "buriti-public");
if (!fs.existsSync(path.join(pub, "index.html"))) {
  console.log("note: no public site folder at", pub, "(site version not checked)");
} else {
  const re = /<strong class="ver" translate="no" id="site-version">v([^<]+)<\/strong>/;
  const pages = ["index.html"];
  for (const d of fs.readdirSync(pub)) if (fs.existsSync(path.join(pub, d, "index.html")) && /^[a-z]{2,3}$/.test(d) && d !== "web") pages.push(path.join(d, "index.html"));
  let seen = 0;
  for (const p of pages) {
    const m = read(path.join(pub, p)).match(re);
    if (!m) { bad(`${p}: the bold version next to the button is missing`); continue; }
    seen++;
    if (m[1] !== version) bad(`${p}: the site says v${m[1]} and Cargo.toml says ${version}`);
  }
  console.log(`site pages with the version: ${seen} of ${pages.length}`);
}
console.log(problems ? `${problems} problem(s)` : "OK: Cargo.toml, Cargo.lock and the site agree");
process.exit(problems ? 1 : 0);
