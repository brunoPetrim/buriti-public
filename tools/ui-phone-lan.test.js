"use strict";
// Structure tests of the 2026-12-11 interface changes: the network window (PIN before the QR code, Close instead of Cancel, a confirmation before
// switching off, the window stays at the top after switching on), the Create image screen and the phone chrome (hamburger, floating menu, drawer).
// The behaviour itself was driven in headless Chrome (see docs/DECISIONS.md D238); these tests keep the structure from drifting. Run: node --test tools/ui-phone-lan.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const WEB = path.join(__dirname, "..", "web");
const LAN = fs.readFileSync(path.join(WEB, "lan.js"), "utf8").split("\r\n").join("\n");
const HTML = fs.readFileSync(path.join(WEB, "index.html"), "utf8").split("\r\n").join("\n");

function between(src, a, b) { const i = src.indexOf(a), j = src.indexOf(b, i + a.length); assert.ok(i >= 0 && j > i, "markers " + a.slice(0, 30)); return src.slice(i, j); }

test("network window: the PIN is pushed before the QR code", () => {
  const r = between(LAN, "function render()", "async function set(");
  assert.ok(r.indexOf('t("lan_pin_hint")') > 0 && r.indexOf("qrBox(") > r.indexOf('t("lan_pin_hint")'), "qrBox after the PIN");
  assert.ok(r.indexOf('t("lan_addr")') < r.indexOf('t("lan_pin")'), "address, then PIN");
});

test("network window: Close instead of Cancel, in the window and when the language changes", () => {
  assert.ok(LAN.includes('id: "lan-close", type: "button" }, t("qz_close"))'));
  assert.ok(LAN.includes('$("lan-close").textContent = t("qz_close")'));
  assert.ok(!/lan-close[^\n]*t\("cancel"\)/.test(LAN));
});

test("network window: turning it off closes the window and asks first; the button has space above it", () => {
  const r = between(LAN, "function render()", "async function set(");
  assert.ok(r.includes("off.onclick = () => askOff();"), "the button asks, it does not switch off");
  assert.ok(/margin-top:\d\d+px/.test(r.slice(r.indexOf("off.onclick"))), "space above the button");
  assert.ok(LAN.includes("function askOff() { dlg.close(); odlg.showModal();"), "the window closes and the question opens");
  assert.ok(LAN.includes('odo.onclick = async () => { odlg.close(); await set(false);'), "only the confirm button switches off");
  assert.ok(LAN.includes('okeep.onclick = () => odlg.close();'), "keeping it on changes nothing");
});

test("network window: after switching on the window stays at the top (the focus never goes to the bottom button)", () => {
  const s = between(LAN, "async function set(", "async function open()");
  assert.ok(s.includes("dlg.scrollTop = 0") && s.includes('ti.focus({ preventScroll: true })'));
  assert.ok(!s.includes('$(on && LAN.enabled ? "lan-disable" : "lan-enable")'), "the old focus on the bottom button is gone");
});

test("header: Create image and Create video are icon buttons with their own screens, not in the written menu", () => {
  const nav = between(HTML, '<nav id="mainnav"', "</nav>");
  assert.ok(!nav.includes('id="t-img"') && !nav.includes('id="t-vid"'));
  assert.ok(HTML.indexOf('id="t-cli"') < HTML.indexOf('id="t-img"') && HTML.indexOf('id="t-img"') < HTML.indexOf('id="t-vid"'));
  assert.ok(HTML.includes('<section id="s-img"') && HTML.includes('<div id="img-screen"></div>'));
  assert.ok(HTML.includes('<section id="s-vid"') && HTML.includes('<div id="vid-screen"></div>'));
  assert.equal((HTML.match(/\["chat", "img", "vid", "aud", "rec", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3, "tab(), the click wiring and the title");
});

test("phone chrome: the buttons are hidden by default and everything of the phone sits inside a media query", () => {
  const css = between(HTML, "<style>", "</style>");
  assert.ok(/\.m-only, #m-backdrop \{ display:none; \}/.test(css), "hidden above 600 px");
  const i = css.indexOf("@media (max-width:600px) {");
  assert.ok(i > 0);
  for (const sel of ["body.m-nav-open nav", "body.m-more-open header .grow", "body.m-conv-open #side", "#m-conv", "#m-menu, #m-more"])
    assert.ok(css.indexOf(sel) > i, sel + " is only in the phone block");
  // before the phone block, nothing may mention the phone classes
  assert.ok(!/m-(nav|more|conv)-open/.test(css.slice(0, i)));
  assert.ok(HTML.includes('id="m-menu"') && HTML.includes('id="m-more"') && HTML.includes('id="m-conv"') && HTML.includes('id="m-backdrop" hidden'));
  assert.ok(HTML.includes('aria-controls="mainnav"') && HTML.includes('id="mainnav"') && HTML.includes('id="morepanel"'));
});

test("phone chrome: the check has teeth (a phone rule outside the media query is seen)", () => {
  const css = between(HTML, "<style>", "</style>");
  const bad = "body.m-conv-open #side { transform:none; }\n" + css;
  const i = bad.indexOf("@media (max-width:600px) {");
  assert.ok(/m-(nav|more|conv)-open/.test(bad.slice(0, i)), "the planted rule is before the phone block and the test above would fail");
});

test("2026-12-12 corrections: Assistant and Folder show only the combos, the catalog title shows the free space, the model line is one row", () => {
  const ORG = fs.readFileSync(path.join(WEB, "organize.js"), "utf8");
  assert.ok(ORG.includes('h("label", { for: "org-preset", class: "sr" }') && ORG.includes('h("label", { for: "org-folder", class: "sr" }'), "labels hidden, kept for screen readers");
  assert.ok(HTML.includes('<span id="cat-free" class="cat-free" hidden></span>') && HTML.includes('fmt(t("cat_free")'));
  assert.ok(HTML.includes('FREE_BYTES = typeof m.free_bytes === "number" ? m.free_bytes : null; paintFree();'), "set when the models are read");
  assert.ok(/<div class="chathead">\s*<button type="button" id="m-conv"[^>]*data-i18n-aria="hist_title"><svg[\s\S]*?<\/svg><\/button>\s*<button type="button" id="modelbar"/.test(HTML), "icon-only conversations button beside the model");
  assert.ok(/#m-menu \{ margin-inline-start:auto; \}/.test(HTML), "hamburger and arrow pushed to the right, beside the status");
});

test("2026-12-12 phone catalog: the four tabs are sections that open and close, only inside the phone media query", () => {
  const css = between(HTML, "<style>", "</style>");
  const i = css.indexOf("@media (max-width:600px) {");
  for (const sel of ["#mlx-tablist { display:contents; }", "#mt-gguf { order:1; }", ".subtab[aria-expanded=true]::after"]) assert.ok(css.indexOf(sel) > i, sel + " only in the phone block");
  assert.ok(HTML.includes("function mlxTap(n)") && HTML.includes('$("mt-gguf").onclick = () => mlxTap("gguf");') && HTML.includes("mlxSub(MLX_SUB); // sets aria-expanded"));
  // a tap on the open section closes it, on the phone only
  assert.ok(/MLX_PHONE\.matches && n === MLX_SUB && !\$\("mp-" \+ n\)\.hidden/.test(HTML));
});

test("free space: a light route, asked again when a download ends and now and then while one runs; the fit badge has room", () => {
  const RS = fs.readFileSync(path.join(__dirname, "..", "src", "server.rs"), "utf8");
  assert.ok(RS.includes('.route("/disk", get(disk_free))') && RS.includes("async fn disk_free("));
  assert.ok(HTML.includes("async function refreshFree()") && HTML.includes('api("/disk")'));
  assert.ok(HTML.includes('prev[p.id].state === "running" && p.state !== "running") freeDirty = true;') && HTML.includes("if (freeDirty ||"));
  assert.ok(/\.fit-wrap \{ margin:10px 0 4px; \}/.test(HTML));
});
