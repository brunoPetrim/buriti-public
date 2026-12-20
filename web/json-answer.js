// "Answer as JSON" in the chat (item 18): a place to paste a JSON schema. The answer is forced by the own engine (`response_format`, same
// shape as /v1); here the text is only checked so that a mistake is told before the message is sent. The server checks everything again.
// The pure part is at the top and is exported for tools/json-answer.test.js.
(function () {
  "use strict";

  // the same list as UNSUPPORTED in src/jsonschema.rs (the test compares them)
  const UNSUPPORTED = [
    "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength", "uniqueItems", "allOf", "not", "if", "then", "else",
    "patternProperties", "propertyNames", "minProperties", "maxProperties", "dependentRequired", "dependentSchemas", "dependencies", "contains", "minContains", "maxContains",
    "prefixItems", "unevaluatedProperties", "unevaluatedItems", "additionalItems",
  ];

  const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

  // the first keyword that cannot be enforced, looking only where a schema is expected (a property may be NAMED "pattern")
  function badKeyword(s, depth) {
    if (!isObject(s) || depth > 64) return "";
    for (const k of Object.keys(s)) if (UNSUPPORTED.indexOf(k) >= 0) return k;
    const inside = [s.items, s.additionalProperties].concat(Object.values(isObject(s.properties) ? s.properties : {}));
    for (const list of [s.anyOf, s.oneOf]) if (Array.isArray(list)) inside.push(...list);
    for (const x of inside) {
      const found = badKeyword(x, depth + 1);
      if (found) return found;
    }
    return "";
  }

  // text of the field -> { format } (what goes in `response_format`) or { key, vars } (the message to show)
  function parse(text) {
    const src = String(text == null ? "" : text).trim();
    if (!src) return { format: { type: "json_object" } };
    let schema;
    try { schema = JSON.parse(src); } catch (e) { return { key: "js_bad_syntax", vars: { detail: String((e && e.message) || e) } }; }
    if (!isObject(schema) && schema !== true) return { key: "js_not_object", vars: {} };
    const name = badKeyword(schema, 0);
    if (name) return { key: "js_keyword", vars: { name } };
    return { format: { type: "json_schema", json_schema: { schema } } };
  }

  // adds the format to the chat request; thinking is turned off, because the constraint starts at the first token of the answer
  function apply(wanted, body) {
    if (wanted && wanted.format) {
      body.response_format = wanted.format;
      body.enable_thinking = false;
    }
    return body;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { UNSUPPORTED, parse, apply };
    return;
  }

  const el = (id) => document.getElementById(id);
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  const message = (r) => sub(t(r.key), r.vars);

  // what to do with the next message: {} (free text), { format } or { error }
  function read() {
    if (!el("js-on").checked) return {};
    const r = parse(el("js-text").value);
    return r.format ? r : { error: message(r) };
  }

  let last = "";
  function show() {
    const on = el("js-on").checked, r = parse(el("js-text").value);
    const text = r.format ? t(r.format.type === "json_object" ? "js_any" : "js_ok") : message(r);
    el("js-status").textContent = text;
    el("js-badge").textContent = on ? t("js_on") : "";
    el("js-text").setAttribute("aria-invalid", r.format ? "false" : "true");
    return text;
  }
  // announced when the field is left or the box is ticked, not at every key
  function tell() {
    const text = show();
    if (el("js-on").checked && text !== last) announce(text);
    last = text;
  }
  el("js-text").addEventListener("input", show);
  el("js-text").addEventListener("change", tell);
  el("js-on").addEventListener("change", tell);
  el("js-box").addEventListener("toggle", show);

  window.jsonAnswer = { read, apply };
})();
