"use strict";
// One temporary folder per process that runs tests, removed when the process ends. Before 0.9.8 the tests left about 100 000 folders in
// the temporary folder of the user in two weeks, and the Windows login took 2 minutes longer because of them.
// A test file only needs `require("./lib-test-temp.js");` before its first use of os.tmpdir(). BURITI_TEST_TMP chooses where the folder is made.
const fs = require("fs"), os = require("os"), path = require("path");
const PREFIX = "buriti-testrun-", DAY = 86400000;
const KEYS = ["TMP", "TEMP", "TMPDIR"];
// folders of runs that were killed: only our own prefix, only older than one day
function sweep(base, now) {
  let n = 0;
  for (const name of fs.readdirSync(base)) {
    if (!name.startsWith(PREFIX)) continue;
    const dir = path.join(base, name);
    try { if (now - fs.statSync(dir).mtimeMs > DAY) { fs.rmSync(dir, { recursive: true, force: true }); n++; } } catch { /* in use: the next run tries again */ }
  }
  return n;
}
// a folder and the environment that sends a child process there
function make(base) {
  const b = base || process.env.BURITI_TEST_TMP || os.tmpdir();
  fs.mkdirSync(b, { recursive: true });
  sweep(b, Date.now());
  const dir = fs.mkdtempSync(path.join(b, PREFIX));
  const env = {}; for (const k of KEYS) env[k] = dir;
  return { dir, env, remove() { try { fs.rmSync(dir, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 }); } catch { /* swept later */ } } };
}
let own = null;
// moves this process and its children to a folder of its own
function useOwn() {
  if (own) return own.dir;
  own = make();
  Object.assign(process.env, own.env);
  process.on("exit", () => own.remove());
  return own.dir;
}
module.exports = { PREFIX, sweep, make, useOwn };
if (require.main !== module && !(module.parent && /[\\/](round|plants)\.js$/.test(module.parent.filename || ""))) useOwn();
