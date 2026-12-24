// Settings: leaving the screen with unsaved changes asks first (the Save button is at the bottom). A structure check of web/index.html, not a browser run.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const HTML = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").replace(/\r\n/g, "\n");
const I18N = fs.readFileSync(path.join(__dirname, "..", "web", "i18n5.js"), "utf8");

test("the main menu goes through the guard, and only a person's edit marks the form as changed", () => {
  assert.ok(/\$\("t-" \+ n\)\.onclick = \(\) => goTab\(n\);/.test(HTML), "nav buttons use goTab");
  assert.ok(/if \(CFG_DIRTY && n !== "cfg" && \$\("s-cfg"\)\.classList\.contains\("on"\)\) \{ askUnsaved\(n\); return; \}/.test(HTML));
  assert.ok(/const mark = \(ev\) => \{ if \(ev\.isTrusted\) CFG_DIRTY = true; \};/.test(HTML), "programmatic changes do not count");
  assert.ok(/readForm\.toString\(\)/.test(HTML), "the fields come from the form reader itself, so a new field is covered");
});

test("saving clears the flag only after the server accepted, leaving without saving reloads the saved values", () => {
  const i = HTML.indexOf('$("save").onclick = () => act(async () => {');
  const j = HTML.indexOf("CFG_DIRTY = false;", i);
  const k = HTML.indexOf("await loadConfig();", i);
  assert.ok(i > 0 && j > i && j < k, "flag cleared after the PUT, before reloading");
  assert.ok(/cfgu-leave"\)\.onclick = \(\) => \{ CFG_DIRTY = false; d\.close\(\); loadConfig\(\)/.test(HTML));
  assert.ok(/addEventListener\("beforeunload"/.test(HTML), "closing the tab asks too");
});

test("the five texts of the dialog exist in the app", () => {
  for (const k of ["cfgu_title", "cfgu_body", "cfgu_save", "cfgu_leave", "cfgu_stay"]) assert.ok(I18N.includes('"' + k + '"'), k);
});
