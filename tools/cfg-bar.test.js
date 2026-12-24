// The Save / Start / Stop buttons of Settings sit in a sticky bar (`.cfgbar`) so they stay on screen while the long form scrolls; the buttons keep their ids.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const html = fs.readFileSync(path.join(__dirname, '..', 'web', 'index.html'), 'utf8').replace(/\r\n/g, '\n');

test('the Settings buttons are inside the sticky bar and keep their ids and the message line', () => {
  const m = /<div class="cfgbar" id="cfgbar">([\s\S]*?)\n    <\/div>\n  <\/section>/.exec(html);
  assert.ok(m, 'the bar wraps the buttons at the end of the Settings screen');
  for (const id of ['save', 'start', 'stop', 'cfgmsg']) assert.ok(m[1].includes(`id="${id}"`), id);
  assert.ok(/\.cfgbar \{[^}]*position:sticky;[^}]*bottom:0;/.test(html), 'sticky at the bottom');
  assert.ok(/\.cfgbar \{[^}]*background:var\(--bg\)/.test(html), 'an opaque background so the form does not show through');
});
test('the bar is a plain div: no click handler on a div (accessibility rule), the buttons are buttons', () => {
  assert.ok(!/<div class="cfgbar"[^>]*onclick/.test(html));
  assert.ok(/<button class="btn" id="save"/.test(html));
});
