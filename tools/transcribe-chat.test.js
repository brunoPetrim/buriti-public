// Tests of web/transcribe-chat.js (the chat's "Transcribe audio" button, A35-DECIDE): the pure logic (what goes in the message box, which text to show for
// a failed call, the limits) and the wiring (the page, the server route, the module list). The planted bugs of the round
// (BURITI_PLANT_A35_DECIDE_AUDIO=<n>, read here and applied to a copy of the source text; always off in the program) are listed in MUTANTS: the last test
// runs every one and checks that the scenario fails.
// Run: node --test tools/transcribe-chat.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const SRC0 = read("web", "transcribe-chat.js");

const MUTANTS = [
  // 1: the text replaces what the user already typed
  ['return c.replace(/\\s+$/, "") + "\\n" + x;', "return x;"],
  // 2: an empty transcription wipes the box
  ['if (!x) return String(current == null ? "" : current);', 'if (!x) return "";'],
  // 3: a too-large body is not told apart (413 falls to the generic text)
  ['if (status === 413) return "ts_toolarge";', ""],
  // 4: the answer of a model that cannot hear is shown as a raw failure
  ['if (m.includes("does not accept audio") || m.includes("need the whisper")) return "ts_no_engine";', ""],
  // 5: the length limit is off by one minute-scale (10 minutes become 100)
  ["MAX_S = 600", "MAX_S = 6000"],
  // 6: the text field of the answer is not read (a `result` field instead)
  ['body && typeof body.text === "string" ? body.text.trim() : ""', 'body && typeof body.result === "string" ? body.result.trim() : ""'],
  // 7: the message is sent by the button (the page must never send it)
  ["box.focus();\n      announce(t(\"ts_done\"));", "box.focus();\n      document.getElementById(\"send\").click();\n      announce(t(\"ts_done\"));"],
  // 8: the audio is kept as an attachment (it must not be)
  ['fd.append("model", "buriti");', 'fd.append("model", "buriti"); PENDING.push({ kind: "audio" });'],
];
function mutated(n) {
  const [from, to] = MUTANTS[n - 1];
  assert.ok(SRC0.includes(from), "mutant " + n + " no longer matches the source");
  return SRC0.replace(from, to);
}
const PLANT = Number(process.env.BURITI_PLANT_A35_DECIDE_AUDIO || 0);
const SRC = PLANT ? mutated(PLANT) : SRC0;
function pure(src) { const m = { exports: {} }; new Function("module", "window", "document", src)(m, undefined, undefined); return m.exports; }

function pureScenario(src) {
  const X = pure(src);
  const eq = assert.deepStrictEqual;
  // what goes in the box
  eq(X.mergeText("", " Hello there. "), "Hello there.");
  eq(X.mergeText("   ", "Hello"), "Hello");
  eq(X.mergeText(null, "Hello"), "Hello");
  eq(X.mergeText("Already typed  \n", "Hello"), "Already typed\nHello", "after what is typed, on a new line");
  eq(X.mergeText("Already typed", ""), "Already typed", "an empty transcription changes nothing");
  eq(X.mergeText("Already typed", "   "), "Already typed");
  eq(X.mergeText("Already typed", undefined), "Already typed");
  // the answer of the route
  eq(X.textOf({ text: "  hi  " }), "hi");
  eq(X.textOf({ text: 5 }), "");
  eq(X.textOf(null), "");
  eq(X.textOf({}), "");
  // which text to show for a failure (the messages are the real ones of src/transcribe.rs)
  eq(X.errorKey(413, null), "ts_toolarge");
  eq(X.errorKey(409, { message: "x", type: "model_not_ready", param: null, code: null }), "ts_not_ready"); // the real shape (`oai_err`)
  eq(X.errorKey(400, { message: "The active model or engine does not accept audio. Load an audio model (Voxtral Mini) with its audio projector." }), "ts_no_engine");
  eq(X.errorKey(400, { message: "Translation, `prompt` and `beam_size` need the Whisper engine: choose Whisper" }), "ts_no_engine");
  eq(X.errorKey(400, { message: "The audio is too short (0.5 s). A clip under 1.5 s may be answered instead of transcribed" }), "ts_short");
  eq(X.errorKey(502, { message: "boom" }), "ts_failed");
  eq(X.errorKey(500, "plain text"), "ts_failed");
  eq(X.errorKey(500, undefined), "ts_failed");
  // limits
  eq([X.MAX_S, X.MAX_FILE], [600, 20 * 1024 * 1024]);
  eq([X.tooBig(1000), X.tooBig(20 * 1024 * 1024), X.tooBig(20 * 1024 * 1024 + 1), X.tooBig(-1), X.tooBig(NaN)], [false, false, true, true, true]);
  eq([X.lengthProblem(16000 * 600), X.lengthProblem(16000 * 600 + 1), X.lengthProblem(1599), X.lengthProblem(1600), X.lengthProblem(0)], ["", "long", "short", "", "short"]);
}

function wiringScenario(src) {
  // the page never sends by itself and keeps nothing of the audio
  assert.ok(!/getElementById\("send"\)|\.requestSubmit|\.submit\(/.test(src), "must not send the message");
  assert.ok(!/PENDING|localStorage|sessionStorage\.setItem/.test(src), "must not keep the audio");
  assert.ok(!/\.innerHTML\s*=/.test(src));
  assert.ok(/announce\(/.test(src));
  assert.ok(/"\/api\/transcribe"/.test(src) && /"X-Buriti-Token": TOKEN/.test(src));
}

test("pure helpers of the button", () => { pureScenario(SRC); });

test("the page and the server wire the button", () => {
  const index = read("web", "index.html");
  assert.ok(/<button[^>]*id="ts-btn"[^>]*type="button"[^>]*data-i18n-aria="ts_btn"/.test(index), "a real button with a label");
  assert.ok(index.includes('id="ts-input"') && index.includes('<script src="/transcribe-chat.js"></script>'));
  assert.ok(!/<div[^>]*id="ts-btn"/.test(index));
  const server = read("src", "server.rs");
  assert.ok(server.includes('"/transcribe-chat.js"') && server.includes('.route("/transcribe", post(crate::transcribe::handler)'));
  assert.ok(read("src", "webdev.rs").includes('"transcribe-chat.js"'));
});

test("the source keeps the rules of the page", () => { wiringScenario(SRC); });

test("every ts_ key used by the script is in the keys of the round or in the app", () => {
  const keysFile = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  const keys = fs.existsSync(keysFile) ? JSON.parse(fs.readFileSync(keysFile, "utf8")) : {};
  const en = require("./lib-i18n-en").english();
  const used = new Set([...SRC.matchAll(/\b(ts_[a-z_]+)\b/g)].map((m) => m[1]).concat([...read("web", "index.html").matchAll(/data-i18n(?:-aria|-title)?="(ts_[a-z_]+)"/g)].map((m) => m[1])));
  assert.ok(used.size >= 8, "the keys were found");
  for (const k of used) assert.ok(k in keys || k in en, k + " missing");
});

test("every planted bug is caught by a scenario", () => {
  if (PLANT) return; // one mutant at a time is run through the environment variable; the full sweep is here
  for (let n = 1; n <= MUTANTS.length; n++) {
    const src = mutated(n);
    let caught = false;
    for (const f of [pureScenario, wiringScenario]) {
      try { f(src); } catch (e) { caught = true; break; }
    }
    assert.ok(caught, "planted bug " + n + " was not caught");
  }
});
