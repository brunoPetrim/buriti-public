// Structure test of the Settings and Help icon buttons (0.8.7, item 82): they live in #morepanel beside the network and theme buttons,
// keep the ids t-cfg and t-help, are real buttons with an accessible name and a tooltip, and the tab code still marks them with aria-current.
// Each check also runs against a mutated copy of the source (planted bug) and must fail there.
// Run: node --test tools/menu-icons.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const ROOT = path.join(__dirname, "..");
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));
const between = (s, a, b) => { const i = s.indexOf(a); assert.ok(i >= 0, "missing " + a); const j = s.indexOf(b, i); assert.ok(j > i, "missing " + b); return s.slice(i, j); };

function check(html) {
  const nav = between(html, '<nav id="mainnav"', "</nav>");
  assert.ok(!nav.includes("t-cfg") && !nav.includes("t-help") && !nav.includes("t-lora") && !nav.includes("t-cli") && !nav.includes("t-api") && !nav.includes("t-rec") && !nav.includes("t-cmp") && !nav.includes("t-img") && !nav.includes("t-vid") && !nav.includes("t-aud"), "Create image, Create video, Create audio, Settings, Help, Recipes, Customize, Buriti Code and Buriti CLI are icons, not in the main menu");
  for (const id of ["t-chat", "t-models"]) assert.ok(nav.includes('id="' + id + '"'), id + " stays in the menu");
  const panel = between(html, '<div class="grow" id="morepanel">', 'id="pillbox"');
  for (const [id, key] of [["t-api", "tab_api"], ["t-cli", "cli_tab"], ["t-img", "img_screen_tab"], ["t-vid", "vid_screen_tab"], ["t-aud", "aud_screen_tab"], ["t-cmp", "cmp_models_tip"], ["t-rec", "rec_tab"], ["t-agent", "agent_tab"], ["t-lora", "cust_tab"], ["t-cfg", "tab_cfg"], ["t-help", "tab_help"]]) {
    const re = new RegExp('<span class="tipbox"><button id="' + id + '" class="btn sec sm navicon" type="button" data-i18n-aria="' + key + '" aria-describedby="' + id + '-tip"><svg [^>]*aria-hidden="true"[\\s\\S]*?</svg></button><span id="' + id + '-tip" class="tip" role="tooltip" data-i18n="' + key + '"></span></span>');
    assert.ok(re.test(panel), id + ": icon button with tooltip in #morepanel");
    assert.ok(!new RegExp('id="' + id + '"[^>]*data-i18n="').test(panel), id + ": no text in the icon button");
  }
  // order: before the theme and network buttons
  const pos = (id) => panel.indexOf('id="' + id + '"');
  assert.ok(pos("t-img") >= 0 && pos("lan-btn") < pos("t-api") && pos("t-api") < pos("t-cli") && pos("t-cli") < pos("t-cfg") && pos("t-img") < pos("t-vid") && pos("t-vid") < pos("t-aud") && pos("t-aud") < pos("t-cmp") && pos("t-cmp") < pos("t-rec") && pos("t-rec") < pos("t-agent") && pos("t-agent") < pos("t-lora") && pos("t-lora") < pos("lan-btn") && pos("lan-btn") < pos("t-cfg") && pos("t-cfg") < pos("theme") && pos("theme") < pos("t-help") && pos("t-help") < pos("lang"), "order");
  // the screens still point at the buttons and the tab code still drives them
  assert.ok(html.includes('<section id="s-cfg" aria-labelledby="t-cfg">') && html.includes('<section id="s-help" aria-labelledby="t-help">'), "aria-labelledby");
  assert.ok(html.includes('for (const n of ["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"]) $("t-" + n).onclick = () => goTab(n);'), "click handlers");
  assert.ok(html.includes('$("t-" + n).setAttribute("aria-current", "true")'), "aria-current");
  assert.ok(html.includes('function tabName(n) { const b = $("t-" + n); return b.textContent || b.getAttribute("aria-label") || ""; }'), "name of an icon tab");
  assert.ok(html.includes('document.title = "Buriti — " + tabName(name);'), "title from the name");
  // CSS: open-screen colour and focus ring, both outside the phone block (they apply everywhere)
  const css = between(html, "<style>", "</style>");
  const phone = css.indexOf("@media (max-width:600px) {");
  const on = css.indexOf("button.navicon.on {"), foc = css.indexOf("button.navicon:focus-visible {");
  assert.ok(on > 0 && on < phone && foc > 0 && foc < phone, "styles");
  // the phone floating group is the one that holds them
  assert.ok(html.includes('aria-controls="morepanel"') && css.indexOf("body.m-more-open header .grow", phone) > 0, "phone group");
}
test("the real source passes", () => { check(INDEX); });
test("every text exists in the app English table", () => {
  const EN = require("./lib-i18n-en.js").english();
  assert.ok(EN.tab_cfg === "Settings" && EN.tab_help === "Help");
});
test("tab() marks the icon buttons like the others (DOM stub)", () => {
  // run the real tab() body against stubs
  const src = between(INDEX, "function tabName(n)", "// aviso curto");
  const els = {};
  const mk = (id, text) => { const cl = new Set(); els[id] = { textContent: text, attrs: {}, classList: { toggle: (c, on) => (on ? cl.add(c) : cl.delete(c)), has: (c) => cl.has(c), contains: (c) => cl.has(c) }, setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; }, getAttribute(k) { return this.attrs[k] || null; } }; };
  for (const n of ["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"]) { mk("s-" + n, ""); mk("t-" + n, n === "cfg" || n === "help" || n === "api" || n === "cli" || n === "lora" || n === "img" || n === "vid" ? "" : n); }
  els["t-cfg"].attrs["aria-label"] = "Settings"; els["t-help"].attrs["aria-label"] = "Help";
  const document = { body: { classList: { toggle() {} } }, title: "", querySelectorAll: () => [] };
  const f = new Function("$", "document", "window", src + "; return tab;");
  const tab = f((id) => els[id], document, { scrollTo() {} });
  tab("cfg");
  assert.ok(els["t-cfg"].classList.has("on") && els["t-cfg"].attrs["aria-current"] === "true");
  assert.ok(!els["t-help"].classList.has("on") && !("aria-current" in els["t-help"].attrs));
  assert.ok(els["s-cfg"].classList.has("on"));
  assert.strictEqual(document.title, "Buriti — Settings");
  tab("help");
  assert.ok(els["t-help"].classList.has("on") && !("aria-current" in els["t-cfg"].attrs) && document.title === "Buriti — Help");
  tab("chat");
  assert.ok(!els["t-help"].classList.has("on") && document.title === "Buriti — chat");
});
test("planted bugs are caught", () => {
  const nav = '    <button id="t-models" data-i18n="tab_models"></button>\n';
  const bugs = [
    INDEX.replace(nav, nav + '    <button id="t-cfg" data-i18n="tab_cfg"></button>\n'),
    INDEX.replace('<button id="t-help" class="btn sec sm navicon" type="button"', '<div id="t-help" class="btn sec sm navicon"'),
    INDEX.replace('aria-describedby="t-cfg-tip"', ""),
    INDEX.replace('role="tooltip" data-i18n="tab_help"', 'data-i18n="tab_help"'),
    INDEX.replace('data-i18n-aria="tab_help"', 'data-i18n="tab_help"'),
    INDEX.replace('<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><circle', '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" focusable="false"><circle'),
    INDEX.replace('document.title = "Buriti — " + tabName(name);', 'document.title = "Buriti — " + $("t-" + name).textContent;'),
    INDEX.replace("button.navicon:focus-visible {", "button.navicon:focus {"),
  ];
  bugs.forEach((b, i) => { assert.notStrictEqual(b, INDEX, "mutation " + i + " did not change the source"); assert.throws(() => check(b), undefined, "planted bug " + i + " not caught"); });
});
