// Wiring test of the autocomplete (FIM) settings control: ids exist in web/index.html, the form reads and writes fim_mode and fim_model_path,
// the Rust settings have the same names, and every text the control asks for is in NEW-I18N-KEYS.json or in the app's English table.
// Each check also runs against a mutated copy of the source (planted bug) and must fail there.
// Run: node --test tools/fim-settings.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const ROOT = path.join(__dirname, "..");
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));
const CONFIG = LF(fs.readFileSync(path.join(ROOT, "src", "config.rs"), "utf8"));
const FIM = LF(fs.readFileSync(path.join(ROOT, "src", "fim.rs"), "utf8"));
let NEWK = {};
try { NEWK = JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8")); } catch {}
let EN = {};
try { EN = require("./lib-i18n-en.js").english(); } catch {}
const KEYS = ["fim_label", "fim_auto", "fim_off", "fim_path_label", "fim_hint", "help_gl_fim_any", "api_lim_fim"];

function check(index, config, fim) {
  for (const id of ["fimmode", "fimpath", "fimbrowse", "fimhint"]) assert.ok(index.includes('id="' + id + '"'), "missing id " + id);
  assert.ok(/<select id="fimmode"[^>]*aria-describedby="fimhint"/.test(index), "select without description");
  assert.ok(/<button class="btn sec" type="button" id="fimbrowse"/.test(index), "browse control must be a button");
  assert.ok(index.includes('<label for="fimmode"') && index.includes('<label for="fimpath"'), "labels");
  assert.ok(index.includes('fim_mode: $("fimmode").value || "auto"'), "form does not read fim_mode");
  assert.ok(index.includes('fim_model_path: $("fimpath").value.trim()'), "form does not read fim_model_path");
  assert.ok(index.includes('$("fimmode").value = s.fim_mode === "off" ? "off" : "auto"'), "form does not show fim_mode");
  assert.ok(index.includes('$("fimpath").value = s.fim_model_path || ""'), "form does not show fim_model_path");
  assert.ok(index.includes('announce(t("fim_path_label")'), "browse result is not announced");
  assert.ok(config.includes("pub fim_mode: String") && config.includes("pub fim_model_path: String"), "rust settings");
  assert.ok(fim.includes('"line_code": line_code, "line": line'), "plan route has no line");
}
const get = (k) => NEWK[k] || EN[k];
test("the real sources pass", () => { check(INDEX, CONFIG, FIM); });
test("every text of the control exists in English", () => {
  for (const k of KEYS) assert.ok(typeof get(k) === "string" && get(k).length > 0, "no English text for " + k);
  assert.ok(/any model whose vocabulary has FIM tokens/.test(get("fim_hint")));
  assert.ok(/any model whose vocabulary has FIM tokens/.test(get("api_lim_fim")));
});
test("planted bugs are caught", () => {
  const bugs = [
    [INDEX.replace('fim_mode: $("fimmode").value || "auto", ', ""), CONFIG, FIM],
    [INDEX.replace('<button class="btn sec" type="button" id="fimbrowse"', '<div class="btn sec" id="fimbrowse"'), CONFIG, FIM],
    [INDEX.replace('announce(t("fim_path_label")', "(t(\"fim_path_label\")"), CONFIG, FIM],
    [INDEX, CONFIG.replace("pub fim_mode: String", "pub fim_mode_x: String"), FIM],
    [INDEX, CONFIG, FIM.replace('"line_code": line_code, "line": line', '"line_code": line_code')],
  ];
  bugs.forEach((b, i) => assert.throws(() => check(...b), undefined, "planted bug " + i + " not caught"));
});
