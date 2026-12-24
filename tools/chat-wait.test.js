// The line under the thinking animation of the chat (a46): after 2 s it says whether the model is loading or the message is being read, with the seconds.
// A structure check of web/index.html, not a browser run.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const HTML = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").replace(/\r\n/g, "\n");
const I18N = fs.readFileSync(path.join(__dirname, "..", "web", "i18n5.js"), "utf8");

test("the wait line names the stage from the engine state, starts after 2 s and is stopped with the timer", () => {
  const i = HTML.indexOf("const dots = () => {");
  assert.ok(i > 0, "dots()");
  const body = HTML.slice(i, i + 900);
  assert.ok(/engineState === "starting" \|\| engineState === "sleeping" \|\| engineState === "stopped"/.test(body), "loading states");
  assert.ok(/s >= 2 \? fmt\(t\(loading \? "chat_wait_load" : "chat_wait_read"\), \{ s \}\) : ""/.test(body), "text only after 2 s");
  assert.ok(/return setInterval\(paint, 500\)/.test(body), "an interval, so clearInterval(dotsTimer) stops it");
  assert.ok(/"aria-hidden": "true"/.test(body), "the screen reader is already told by announce(), not every half second");
});

test("the two texts exist and carry the seconds marker", () => {
  for (const k of ["chat_wait_load", "chat_wait_read"]) {
    const m = new RegExp('"' + k + '": "([^"]*)"').exec(I18N);
    assert.ok(m && m[1].includes("{s}"), k);
  }
});
