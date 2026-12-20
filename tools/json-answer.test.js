// Checks web/json-answer.js (item 18). Pure functions only; reads src/jsonschema.rs to compare the keyword list. Usage: node tools/json-answer.test.js
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const ja = require(path.join(root, "web", "json-answer.js"));

const rust = fs.readFileSync(path.join(root, "src", "jsonschema.rs"), "utf8");
const list = rust.slice(rust.indexOf("const UNSUPPORTED"), rust.indexOf("];", rust.indexOf("const UNSUPPORTED")));
assert.deepStrictEqual(ja.UNSUPPORTED, [...list.slice(list.indexOf("= &[")).matchAll(/"([A-Za-z]+)"/g)].map((m) => m[1]));

assert.deepStrictEqual(ja.parse("  ").format, { type: "json_object" });
assert.deepStrictEqual(ja.parse('{"type":"integer"}').format, { type: "json_schema", json_schema: { schema: { type: "integer" } } });
assert.strictEqual(ja.parse("{type:1}").key, "js_bad_syntax");
assert.strictEqual(ja.parse("[1]").key, "js_not_object");
assert.strictEqual(ja.parse("3").key, "js_not_object");
assert.strictEqual(ja.parse('{"type":"string","pattern":"a"}').vars.name, "pattern");
assert.strictEqual(ja.parse('{"type":"array","items":{"type":"number","minimum":1}}').vars.name, "minimum");
assert.strictEqual(ja.parse('{"anyOf":[{"type":"string","maxLength":2}]}').vars.name, "maxLength");
assert.ok(ja.parse('{"type":"object","properties":{"pattern":{"type":"string"}}}').format, "a property may be named like a keyword");

const body = ja.apply(ja.parse("{}"), { messages: [] });
assert.strictEqual(body.response_format.type, "json_schema");
assert.strictEqual(body.enable_thinking, false);
assert.deepStrictEqual(ja.apply({}, { messages: [] }), { messages: [] });

const html = fs.readFileSync(path.join(root, "web", "index.html"), "utf8");
for (const id of ["js-box", "js-on", "js-text", "js-status", "js-badge"]) assert.ok(html.includes('id="' + id + '"'), id);
assert.ok(html.includes('<script src="/json-answer.js"></script>'));
assert.ok(html.includes('jsonAnswer.apply(wanted, thinkBody('));
console.log("json-answer: OK");
