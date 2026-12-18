// The English table of the interface, read from web/i18n*.js (the texts the program itself serves). The node tests of a screen use it instead of a
// hand-kept copy of the new keys: a text added to the app is seen by its test at once, and nothing has to be copied or forgotten (0.8.5, the three
// "keys-en" fixtures needed an update in every round). Only evaluates the translation objects, like tools/check-i18n.js.
const fs = require("fs");
const path = require("path");
let cache = null;
function tables() {
  if (!cache) {
    let src = "";
    for (const f of ["i18n.js", "i18n2.js", "i18n3.js", "i18n4.js", "i18n5.js"]) {
      const p = path.join(__dirname, "..", "web", f);
      if (fs.existsSync(p)) src += fs.readFileSync(p, "utf8") + "\n";
    }
    cache = new Function(src + "; return { I18N, LANG_NAMES };")();
  }
  return cache;
}
// a copy of the whole English table (key -> text)
function english() { return Object.assign({}, tables().I18N.en); }
// only the English keys that match `re`
function pick(re) {
  const e = tables().I18N.en, o = {};
  for (const k of Object.keys(e)) if (re.test(k)) o[k] = e[k];
  return o;
}
module.exports = { tables, english, pick };
