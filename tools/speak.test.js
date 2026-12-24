// The speaker button of the chat (web/speak.js, 0.9.1): the text that is spoken, the choice of the voice, and the wiring in the page, the
// server and the settings. Run: node --test tools/speak.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { english } = require("./lib-i18n-en.js");

const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8");
const SRC = read("web", "speak.js");
const INDEX = read("web", "index.html");
const S = require("../web/speak.js");

test("what is spoken: no reasoning, no code, no addresses, no marks", () => {
  const c = S.cleanForSpeech;
  assert.equal(c("<think>vou pensar</think>Ola, mundo."), "Ola, mundo.");
  assert.equal(c("<think>sem fim ainda"), "");
  assert.equal(c("Veja:\n```js\nconst x = 1;\n```\nPronto."), "Veja:\nPronto.");
  assert.equal(c("Veja:\n```js\nnunca fecha"), "Veja:");
  assert.equal(c("Use `npm test` agora."), "Use npm test agora.");
  assert.equal(c("Leia [a documentacao](https://exemplo.invalid/doc) hoje."), "Leia a documentacao hoje.");
  assert.equal(c("Veja https://exemplo.invalid/a?b=1 e pronto."), "Veja e pronto.");
  assert.equal(c("Isto e **muito** importante."), "Isto e muito importante.");
  assert.equal(c("Isto e __muito__ importante."), "Isto e muito importante.");
  assert.equal(c("Isto e *muito* importante."), "Isto e muito importante.");
  assert.equal(c("## Titulo\ntexto"), "Titulo\ntexto");
  assert.equal(c("- um\n- dois\n1. tres"), "um\ndois\ntres");
  assert.equal(c("> citacao"), "citacao");
  assert.equal(c("![gato](x.png) e um gato"), "gato e um gato");
  assert.equal(c("| a | b |\n|---|---|\n| 1 | 2 |").replace(/\s+/g, " ").includes("---"), false);
  assert.equal(c("a <b>forte</b> c"), "a forte c");
  assert.equal(c(null), "");
  assert.equal(c("   \n  "), "");
  // a snake_case word and a product of numbers keep their characters apart, nothing is eaten
  assert.ok(c("a variavel meu_nome vale 2*3").includes("meu"));
});

test("a long answer is cut at the end of a sentence below the server limit", () => {
  assert.deepEqual(S.limitText("curto.", 100), { text: "curto.", cut: false });
  const long = ("Uma frase de teste aqui. ").repeat(400);
  const r = S.limitText(long, 4000);
  assert.ok(r.cut && r.text.length <= 4000 && r.text.endsWith("."), r.text.slice(-30));
  const noStop = S.limitText("a".repeat(5000), 4000);
  assert.ok(noStop.cut && noStop.text.length === 4000);
  assert.equal(S.MAX_CHARS, 4000);
});

test("which voice speaks: the one of the settings, else the smallest installed", () => {
  const e = (id, voices, extra) => Object.assign({ id, installed: true, available: true, voices: (voices || ["a", "b"]).map((x) => ({ id: x })) }, extra || {});
  const cat = [e("kitten-tts-2-mini-pt", ["m1"]), e("kitten-tts-2-nano-pt", ["n1", "n2"]), e("kitten-tts-2-pico-pt", ["p1"])];
  assert.deepEqual(S.pick(cat, {}), { model: "kitten-tts-2-nano-pt", voice: "n1", speed: 1 });
  assert.deepEqual(S.pick(cat, { speak_model: "kitten-tts-2-mini-pt", speak_voice: "m1", speak_speed: 1.5 }), { model: "kitten-tts-2-mini-pt", voice: "m1", speed: 1.5 });
  // a voice of another model or a model that is gone falls back
  assert.equal(S.pick(cat, { speak_model: "kitten-tts-2-nano-pt", speak_voice: "m1" }).voice, "n1");
  assert.equal(S.pick(cat, { speak_model: "gone" }).model, "kitten-tts-2-nano-pt");
  // not installed or not available models never speak
  assert.equal(S.pick([e("kitten-tts-2-nano-pt", null, { installed: false })], {}), null);
  assert.equal(S.pick([e("canora-portuguese", null, { available: false })], {}), null);
  assert.equal(S.pick([], {}), null);
  // a speed outside 0.5 to 2 is 1
  for (const bad of [0, 0.4, 2.5, NaN, "x", undefined]) assert.equal(S.pick(cat, { speak_speed: bad }).speed, 1, String(bad));
  assert.equal(S.pick(cat, { speak_speed: 0.5 }).speed, 0.5);
  assert.equal(S.pick(cat, { speak_speed: 2 }).speed, 2);
});

test("the speech is never kept and the text never goes into an address", () => {
  assert.ok(/keep: false/.test(SRC), "keep: false");
  assert.ok(!/api\([^)]*(rawText|lim\.text|text)/.test(SRC.replace(/post\("\/audiogen\/speak"[^;]*;/, "")), "no text in a GET address");
  assert.ok(!/\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(SRC), "no innerHTML");
  assert.ok(!/console\.(log|error)\(/.test(SRC), "no console output");
  assert.ok(!/announce\([^)]*(rawText|lim\.text)/.test(SRC), "the text is never announced");
});

test("the button is wired: page, server, development list, addTools, settings form", () => {
  assert.ok(INDEX.includes('<script src="/speak.js"></script>'));
  assert.ok(read("src", "server.rs").includes('"/speak.js"'));
  assert.ok(read("src", "webdev.rs").includes('"speak.js"'));
  assert.ok(/window\.Speak \? window\.Speak\.button\(\(\) => m\.raw\)/.test(INDEX), "addTools adds the button");
  assert.ok(/tog, cp, spk\)/.test(INDEX), "the button sits in the tools row of the answer");
  for (const id of ["spkmodel", "spkvoice", "spkspeed", "spkhint"]) assert.ok(new RegExp('id="' + id + '"').test(INDEX), id);
  assert.ok(/speak_model: \$\("spkmodel"\)\.value/.test(INDEX) && /speak_voice: \$\("spkvoice"\)\.value/.test(INDEX) && /speak_speed: \+\$\("spkspeed"\)\.value/.test(INDEX), "readForm sends the three settings");
  assert.ok(/window\.Speak\.paintSettings\(s\)/.test(INDEX), "the settings screen paints the block");
  // the settings exist in the server
  const cfg = read("src", "config.rs");
  for (const f of ["speak_model", "speak_voice", "speak_speed"]) assert.ok(cfg.includes("pub " + f), f);
});

test("every text of the button exists in English and the accessibility rules hold", () => {
  const en = english();
  const used = new Set();
  for (const m of SRC.matchAll(/["'](spk_[a-z0-9_]+)["']/g)) used.add(m[1]);
  for (const m of INDEX.matchAll(/data-i18n="(spk_[a-z0-9_]+)"/g)) used.add(m[1]);
  assert.ok(used.size >= 12, "found " + used.size);
  for (const k of used) assert.ok(k in en, "text missing: " + k);
  assert.ok(!/<div[^>]*onclick/.test(SRC), "no clickable div");
  assert.ok(/h\("button", \{ type: "button"/.test(SRC), "a real button with a type");
  assert.ok(/aria-pressed/.test(SRC) && /aria-label/.test(SRC) && /aria-hidden", "true"/.test(SRC), "name, state, decorative icon");
});

test("the language of the text and of the screen choose the voice and are sent to the server", () => {
  const e = (id, langs, extra) => Object.assign({ id, installed: true, available: true, langs, voices: [{ id: "v1" }] }, extra || {});
  const cat = [e("kitten-tts-2-nano-pt", ["pt-BR"]), e("supertonic-3", ["en", "pt", "fr", "es"])];
  const EN = "This is the answer to your question about the weather and it is not very long at all.";
  const PT = "Esta é a resposta para a sua pergunta sobre o tempo e não é muito longa, como você pode ver.";
  assert.equal(S.detectLang(EN), "en");
  assert.equal(S.detectLang(PT), "pt-BR");
  assert.equal(S.detectLang("ok"), null, "too short to tell");
  assert.equal(S.detectLang("zzz qqq www eee rrr ttt yyy"), null, "no known words");
  // an English text is read by a voice that speaks English, in English, whatever the screen language is
  let c = S.pick(cat, {}, { lang: "en", ui: "pt" });
  assert.deepEqual([c.model, c.lang], ["supertonic-3", "en"]);
  // Portuguese keeps the preferred small Portuguese voice
  c = S.pick(cat, {}, { lang: "pt-BR", ui: "en" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-pt", "pt-BR"]);
  // an unclear text follows the screen language
  c = S.pick(cat, {}, { lang: null, ui: "en" });
  assert.deepEqual([c.model, c.lang], ["supertonic-3", "en"]);
  // no installed voice for the text language: the screen language, then whatever is installed (its own first language, never a refused one)
  c = S.pick([e("kitten-tts-2-nano-pt", ["pt-BR"])], {}, { lang: "en", ui: "en" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-pt", "pt-BR"]);
  // the model chosen in the settings wins when it speaks the language, else it is not used
  c = S.pick(cat, { speak_model: "kitten-tts-2-nano-pt" }, { lang: "en", ui: "pt" });
  assert.equal(c.model, "supertonic-3");
  c = S.pick(cat, { speak_model: "supertonic-3" }, { lang: "pt-BR", ui: "pt" });
  assert.equal(c.model, "supertonic-3");
  assert.ok(S.speaksLang(cat[1], "pt-BR") && !S.speaksLang(cat[0], "en"));
});

test("a text in a language that no installed voice speaks gets a visible notice", () => {
  const SRC = require("fs").readFileSync(require("path").join(__dirname, "..", "web", "speak.js"), "utf8");
  assert.ok(/baseOf\(choice\.lang\) !== baseOf\(textLang\)\) say\(btn, T\("spk_other_lang"\)/.test(SRC));
  assert.ok(/"spk_other_lang"/.test(require("fs").readFileSync(require("path").join(__dirname, "..", "web", "i18n5.js"), "utf8")));
});

test("a plain language code finds the voice that lists a regional one (en -> en-US) and sends the voice's own code", () => {
  const e = (id, langs) => ({ id, installed: true, available: true, langs, voices: [{ id: "v1" }] });
  const cat = [e("kitten-tts-2-nano-pt", ["pt-BR"]), e("kitten-tts-2-nano-en", ["en-US"]), e("kitten-tts-2-nano-es", ["es-ES"]), e("kitten-tts-2-nano-de", ["de"])];
  let c = S.pick(cat, {}, { lang: S.detectLang("Sure, I understand your request. Please provide me with three questions related to Brazil."), ui: "pt" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-en", "en-US"]);
  c = S.pick(cat, {}, { lang: "es", ui: "pt" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-es", "es-ES"]);
  c = S.pick(cat, {}, { lang: "de", ui: "pt" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-de", "de"]);
  c = S.pick(cat, {}, { lang: "pt-BR", ui: "en" });
  assert.deepEqual([c.model, c.lang], ["kitten-tts-2-nano-pt", "pt-BR"]);
  assert.ok(!S.speaksLang(cat[0], "en") && S.speaksLang(cat[1], "en-US") && S.speaksLang(cat[1], "en"));
});
