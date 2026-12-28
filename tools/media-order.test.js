// A picture and a sound clip attached to one message (a69): the page tells the server which one came first. Reads web/index.html, not a browser run.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const HTML = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").replace(/\r\n/g, "\n");
const src = /function mediaOrder\(files\) \{\n[\s\S]*?\n\}/.exec(HTML);
const mediaOrder = new Function(src[0] + "; return mediaOrder;")();

test("the order is the one the files were attached in, and only when both kinds are there", () => {
  const img = { img: {} }, audio = { audio: {} }, text = { text: "x" };
  assert.deepStrictEqual(mediaOrder([img, text, audio]), ["image", "audio"]);
  assert.deepStrictEqual(mediaOrder([audio, img]), ["audio", "image"]);
  for (const one of [[img], [audio, text], [], undefined]) assert.strictEqual(mediaOrder(one), null);
});

test("the request carries it only for a message that sends both", () => {
  assert.ok(HTML.includes("if (o.images && o.audios) o.media_order = mediaOrder(m._files);"));
});

test("adding a picture never looks at the sound already attached, and the other way round", () => {
  const body = (name) => { const i = HTML.indexOf("async function " + name + "("); return HTML.slice(i, HTML.indexOf("\n}\n", i)); };
  assert.ok(!/audio/i.test(body("addImage")), "addImage");
  assert.ok(!/"image"|VISION/.test(body("addAudio")), "addAudio");
});
