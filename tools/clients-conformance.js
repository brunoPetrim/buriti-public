#!/usr/bin/env node
'use strict';
// Client conformance suite (PRIVATE tool; ROADMAP item 62, round a35).
//
//   node tools/clients-conformance.js --base http://127.0.0.1:<port> --key <api key> --model <id> [--only <regex>] [--timeout <s>] [--list]
//
// It replays the REQUESTS that editor and agent clients (OpenAI SDKs, Continue, Cline, OpenClaw, Codex, Anthropic SDKs, Ollama clients)
// are documented to send, and checks the responses the way those clients parse them. It never starts a server, never runs a client,
// uses only the node standard library, and refuses a base URL that is not loopback. It checks SHAPES, never the words of the model
// (a small model answers anything); a case that needs a capability the loaded model may lack (tool calls, embeddings, JSON mode)
// passes with a note when Buriti refuses it with a well-formed error, and fails when the refusal is malformed.
//
// Exit code 0 only when no case FAILED (SKIP is not a failure). The first difference of each failing case is printed.

const http = require('http');

class Skip extends Error {}

// ------------------------------------------------------------------------------------------------ http
function request(ctx, method, path, opts) {
  opts = opts || {};
  const u = new URL(ctx.base);
  const headers = Object.assign({}, opts.headers || {});
  let payload = null;
  if (opts.json !== undefined) {
    payload = Buffer.from(JSON.stringify(opts.json), 'utf8');
    headers['content-type'] = headers['content-type'] || 'application/json';
  } else if (opts.raw !== undefined) {
    payload = Buffer.from(opts.raw, 'utf8');
    headers['content-type'] = headers['content-type'] || 'application/json';
  }
  if (payload) headers['content-length'] = String(payload.length);
  if (opts.auth !== 'none') {
    if (opts.auth === 'x-api-key') headers['x-api-key'] = ctx.key;
    else headers['authorization'] = 'Bearer ' + ctx.key;
  }
  return new Promise((resolve, reject) => {
    const r = http.request({ host: u.hostname, port: u.port, method, path, headers }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, text: Buffer.concat(chunks).toString('utf8') }));
      res.on('error', reject);
    });
    r.setTimeout(ctx.timeoutMs, () => r.destroy(new Error('timeout after ' + ctx.timeoutMs / 1000 + ' s')));
    r.on('error', reject);
    if (payload) r.write(payload);
    r.end();
  });
}

function fail(msg) { throw new Error(msg); }
function expect(cond, msg) { if (!cond) fail(msg); }
function expectEq(got, want, what) { if (got !== want) fail(what + ': expected ' + JSON.stringify(want) + ', got ' + JSON.stringify(got)); }
function isObj(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }
function json(res, what) {
  try { return JSON.parse(res.text); } catch (e) { return fail((what || 'body') + ' is not JSON (status ' + res.status + '): ' + res.text.slice(0, 120)); }
}
function ctype(res) { return String(res.headers['content-type'] || '').toLowerCase(); }

/** Server-sent events the way every SSE parser reads them: blocks split by a blank line, `:` lines are comments. */
function sse(text) {
  const out = [];
  for (const block of text.replace(/\r\n/g, '\n').split('\n\n')) {
    if (!block.trim()) continue;
    let event = null; const data = [];
    for (const line of block.split('\n')) {
      if (line.startsWith(':')) continue;
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
    }
    if (event !== null || data.length) out.push({ event, data: data.join('\n') });
  }
  return out;
}
function ndjson(text) {
  const lines = text.split('\n').filter((l) => l.trim());
  return lines.map((l, i) => { try { return JSON.parse(l); } catch (e) { return fail('NDJSON line ' + (i + 1) + ' is not JSON: ' + l.slice(0, 100)); } });
}

/** OpenAI error body: {"error": {"message": string, "type": string}} */
function checkOaiError(res, what) {
  const b = json(res, what);
  expect(isObj(b.error), what + ': error is not an object: ' + res.text.slice(0, 120));
  expect(typeof b.error.message === 'string' && b.error.message.length > 0, what + ': error.message missing');
  expect(typeof b.error.type === 'string', what + ': error.type missing');
}

const OAI = (ctx, extra) => Object.assign({ model: ctx.model, messages: [{ role: 'user', content: 'Say hi.' }], max_tokens: 24 }, extra || {});
const FINISH = ['stop', 'length', 'tool_calls', 'content_filter'];
const WEATHER = { type: 'function', function: { name: 'get_weather', description: 'Weather of a city', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } };

function checkToolCalls(calls, what) {
  expect(Array.isArray(calls) && calls.length > 0, what + ': tool_calls is empty');
  const ids = new Set();
  for (const c of calls) {
    expect(typeof c.id === 'string' && c.id.length > 0, what + ': tool call without id');
    expect(!ids.has(c.id), what + ': duplicate tool call id ' + c.id);
    ids.add(c.id);
    expectEq(c.type, 'function', what + ': tool call type');
    expect(isObj(c.function) && typeof c.function.name === 'string', what + ': function.name missing');
    expectEq(typeof c.function.arguments, 'string', what + ': function.arguments must be a JSON TEXT');
    try { JSON.parse(c.function.arguments); } catch (e) { fail(what + ': function.arguments is not valid JSON: ' + c.function.arguments.slice(0, 80)); }
  }
}

// ------------------------------------------------------------------------------------------------ cases
// clients: who sends this request (used by docs/AGENT-CLIENTS.md section 7). Order is the order of the run.
const CASES = [];
function kase(id, clients, title, fn) { CASES.push({ id, clients, title, fn }); }

// ---- OpenAI chat completions
kase('oai_models', 'OpenAI SDK, Continue, Cline, OpenClaw, Codex', 'GET /v1/models: {object:"list", data:[{id, object:"model"}]} and the model is listed', async (c) => {
  const r = await request(c, 'GET', '/v1/models');
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.object, 'list', 'object');
  expect(Array.isArray(b.data), 'data is not an array');
  for (const m of b.data) { expectEq(typeof m.id, 'string', 'model id'); expectEq(m.object, 'model', 'model object'); }
  expect(b.data.some((m) => m.id === c.model), 'model ' + c.model + ' is not listed (ids: ' + b.data.map((m) => m.id).slice(0, 6).join(', ') + ')');
});
kase('oai_auth_missing', 'every client', 'no key: 401 with an OpenAI error body', async (c) => {
  const r = await request(c, 'GET', '/v1/models', { auth: 'none' });
  expectEq(r.status, 401, 'status without a key');
  checkOaiError(r, 'missing key');
});
kase('oai_auth_wrong', 'every client', 'a wrong key: 401, never 200', async (c) => {
  const r = await request(c, 'GET', '/v1/models', { auth: 'none', headers: { authorization: 'Bearer wrong-' + c.key } });
  expectEq(r.status, 401, 'status with a wrong key');
});
kase('oai_xapikey', 'Anthropic SDK, Claude-style clients', 'the key in x-api-key is accepted on /v1/models', async (c) => {
  const r = await request(c, 'GET', '/v1/models', { auth: 'x-api-key' });
  expectEq(r.status, 200, 'status with x-api-key');
});
kase('oai_nocors', 'security rule', 'no CORS headers (a web page must not be able to call /v1)', async (c) => {
  const r = await request(c, 'GET', '/v1/models', { headers: { origin: 'https://example.com' } });
  expect(r.headers['access-control-allow-origin'] === undefined, 'access-control-allow-origin is present: ' + r.headers['access-control-allow-origin']);
});
kase('oai_chat', 'OpenAI SDK, OpenClaw, Cline', 'non-streaming chat: object, choices[0].message, finish_reason, usage', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c) });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.object, 'chat.completion', 'object');
  expect(typeof b.id === 'string', 'id missing');
  expectEq(typeof b.created, 'number', 'created');
  expectEq(typeof b.model, 'string', 'model');
  expect(Array.isArray(b.choices) && b.choices.length === 1, 'choices must have one entry');
  expectEq(b.choices[0].index, 0, 'choices[0].index');
  expectEq(b.choices[0].message.role, 'assistant', 'message.role');
  expect(typeof b.choices[0].message.content === 'string', 'message.content must be a string');
  expect(FINISH.includes(b.choices[0].finish_reason), 'finish_reason ' + b.choices[0].finish_reason);
  expect(isObj(b.usage), 'usage missing');
  for (const k of ['prompt_tokens', 'completion_tokens', 'total_tokens']) expect(Number.isInteger(b.usage[k]), 'usage.' + k + ' is not an integer');
  expectEq(b.usage.total_tokens, b.usage.prompt_tokens + b.usage.completion_tokens, 'usage.total_tokens');
});
function parseChatStream(r) {
  expectEq(r.status, 200, 'status');
  expect(ctype(r).startsWith('text/event-stream'), 'content-type is ' + ctype(r));
  const ev = sse(r.text);
  expect(ev.length >= 2, 'fewer than 2 events');
  expectEq(ev[ev.length - 1].data, '[DONE]', 'the last data line');
  expect(ev.filter((e) => e.data === '[DONE]').length === 1, '[DONE] must appear once');
  const chunks = ev.slice(0, -1).map((e, i) => { try { return JSON.parse(e.data); } catch (x) { return fail('event ' + (i + 1) + ' is not JSON: ' + e.data.slice(0, 80)); } });
  for (const k of chunks) expectEq(k.object, 'chat.completion.chunk', 'chunk object');
  return chunks;
}
kase('oai_stream', 'OpenAI SDK, Cline, OpenClaw, Continue', 'streaming chat: chunks with delta, a role first, finish_reason last, [DONE], no usage unless asked', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { stream: true }) });
  const chunks = parseChatStream(r);
  const withChoice = chunks.filter((k) => k.choices && k.choices.length);
  expect(withChoice.length > 0, 'no chunk with choices');
  expectEq(withChoice[0].choices[0].delta.role, 'assistant', 'first delta role');
  const fin = withChoice.filter((k) => k.choices[0].finish_reason);
  expectEq(fin.length, 1, 'chunks with a finish_reason');
  expect(fin[0] === withChoice[withChoice.length - 1], 'the finish_reason chunk is not the last chunk with choices');
  expect(FINISH.includes(fin[0].choices[0].finish_reason), 'finish_reason ' + fin[0].choices[0].finish_reason);
  expect(chunks.every((k) => k.usage === undefined || k.usage === null), 'usage was sent without stream_options.include_usage');
  for (const k of withChoice) expect(k.choices[0].delta.content === undefined || typeof k.choices[0].delta.content === 'string', 'delta.content is not a string');
});
kase('oai_stream_usage', 'OpenAI SDK (Python and JS), Codex, OpenClaw', 'stream_options.include_usage: a last chunk with choices:[] and usage, before [DONE]', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { stream: true, stream_options: { include_usage: true } }) });
  const chunks = parseChatStream(r);
  const last = chunks[chunks.length - 1];
  expect(Array.isArray(last.choices) && last.choices.length === 0, 'the last chunk must have choices:[]');
  expect(isObj(last.usage), 'the last chunk has no usage');
  for (const k of ['prompt_tokens', 'completion_tokens', 'total_tokens']) expect(Number.isInteger(last.usage[k]), 'usage.' + k);
  expect(chunks.slice(0, -1).every((k) => k.usage == null), 'usage appears before the last chunk');
});
kase('oai_parts', 'Continue, Cline, OpenClaw, Codex', 'message content as an array of text parts (and a system message)', async (c) => {
  const body = OAI(c, { messages: [
    { role: 'system', content: [{ type: 'text', text: 'You are terse.' }] },
    { role: 'user', content: [{ type: 'text', text: 'Say hi.' }] },
  ] });
  const r = await request(c, 'POST', '/v1/chat/completions', { json: body });
  expectEq(r.status, 200, 'status');
  expectEq(json(r).object, 'chat.completion', 'object');
});
kase('oai_params', 'OpenAI SDK, Continue, Cline', 'common sampling fields are accepted (temperature, top_p, stop, seed, user, n:1, presence_penalty, frequency_penalty)', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { temperature: 0.2, top_p: 0.9, stop: ['\n\n'], seed: 7, user: 'u1', n: 1, presence_penalty: 0, frequency_penalty: 0 }) });
  expectEq(r.status, 200, 'status');
});
kase('oai_length', 'every client', 'max_tokens:1 ends with finish_reason "length"', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { max_tokens: 1, messages: [{ role: 'user', content: 'Write a long story about a river.' }] }) });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.choices[0].finish_reason, 'length', 'finish_reason');
  expect(b.usage.completion_tokens <= 1, 'completion_tokens is ' + b.usage.completion_tokens);
});
kase('oai_tools_auto', 'Cline, OpenClaw, Continue agent, Codex, OpenAI SDK', 'tools + tool_choice:"auto": text or well-formed tool_calls (finish_reason "tool_calls")', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { max_tokens: 96, tools: [WEATHER], tool_choice: 'auto', parallel_tool_calls: true, messages: [{ role: 'user', content: 'What is the weather in Paris? Use the tool.' }] }) });
  if (r.status === 400) { checkOaiError(r, 'refusal'); throw new Skip('the model refuses tools with a well-formed 400: ' + JSON.parse(r.text).error.message.slice(0, 80)); }
  expectEq(r.status, 200, 'status');
  const m = json(r).choices[0];
  if (m.message.tool_calls && m.message.tool_calls.length) {
    checkToolCalls(m.message.tool_calls, 'tool_calls');
    expectEq(m.finish_reason, 'tool_calls', 'finish_reason with tool calls');
    expect(m.message.content === null || typeof m.message.content === 'string', 'content must be null or a string next to tool_calls');
  } else {
    expect(typeof m.message.content === 'string', 'no tool call and no text');
    throw new Skip('the model answered in text (allowed for auto)');
  }
});
kase('oai_tools_stream', 'Cline, OpenClaw, Codex, OpenAI SDK (accumulates by index)', 'streamed tool call: deltas with index, id and name once, arguments as text that add up to JSON', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { stream: true, max_tokens: 96, tools: [WEATHER], tool_choice: 'auto', messages: [{ role: 'user', content: 'What is the weather in Paris? Use the tool.' }] }) });
  if (r.status === 400) { checkOaiError(r, 'refusal'); throw new Skip('the model refuses tools with a well-formed 400'); }
  const chunks = parseChatStream(r);
  const acc = {};
  let finish = null;
  for (const k of chunks) {
    if (!k.choices || !k.choices.length) continue;
    const d = k.choices[0].delta;
    if (k.choices[0].finish_reason) finish = k.choices[0].finish_reason;
    for (const t of d.tool_calls || []) {
      expectEq(typeof t.index, 'number', 'tool_calls[].index');
      const a = (acc[t.index] = acc[t.index] || { id: '', name: '', args: '' });
      if (t.id) a.id = t.id;
      if (t.function && t.function.name) a.name += t.function.name;
      if (t.function && typeof t.function.arguments === 'string') a.args += t.function.arguments;
    }
  }
  const list = Object.values(acc);
  if (!list.length) throw new Skip('the model answered in text (allowed for auto)');
  for (const a of list) {
    expect(a.id && a.name, 'a streamed call lacks its id or name');
    try { JSON.parse(a.args); } catch (e) { fail('the argument fragments do not add up to JSON: ' + a.args.slice(0, 80)); }
  }
  expectEq(finish, 'tool_calls', 'finish_reason of a streamed call');
});
kase('oai_tool_loop', 'Cline, OpenClaw, Codex, Continue agent', 'the second request of a tool loop (assistant tool_calls with content:null, role "tool" results) is accepted', async (c) => {
  const body = OAI(c, { tools: [WEATHER], messages: [
    { role: 'user', content: 'What is the weather in Paris?' },
    { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } }] },
    { role: 'tool', tool_call_id: 'call_1', content: '18 C and sunny' },
  ] });
  const r = await request(c, 'POST', '/v1/chat/completions', { json: body });
  expectEq(r.status, 200, 'status');
  expectEq(json(r).object, 'chat.completion', 'object');
});
kase('oai_tool_loop_parts', 'Cline, OpenClaw, Codex', 'a tool result whose content is an array of text parts, and two parallel calls with two results', async (c) => {
  const body = OAI(c, { tools: [WEATHER], messages: [
    { role: 'user', content: 'Weather in Paris and Rome?' },
    { role: 'assistant', content: '', tool_calls: [
      { id: 'call_a', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
      { id: 'call_b', type: 'function', function: { name: 'get_weather', arguments: '{"city":"Rome"}' } } ] },
    { role: 'tool', tool_call_id: 'call_a', content: [{ type: 'text', text: '18 C' }] },
    { role: 'tool', tool_call_id: 'call_b', content: [{ type: 'text', text: '25 C' }] },
  ] });
  const r = await request(c, 'POST', '/v1/chat/completions', { json: body });
  expectEq(r.status, 200, 'status');
});
kase('oai_tool_none', 'OpenAI SDK, Cline', 'tool_choice:"none": never a tool call', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { tools: [WEATHER], tool_choice: 'none', messages: [{ role: 'user', content: 'What is the weather in Paris?' }] }) });
  expectEq(r.status, 200, 'status');
  const m = json(r).choices[0];
  expect(!(m.message.tool_calls && m.message.tool_calls.length), 'a tool call came back with tool_choice none');
  expect(m.finish_reason !== 'tool_calls', 'finish_reason tool_calls with tool_choice none');
});
kase('oai_tool_required', 'Codex, OpenAI SDK, OpenClaw', 'tool_choice:"required": a valid call, or a well-formed refusal (the XML-call models cannot force it, gap G3)', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { max_tokens: 96, tools: [WEATHER], tool_choice: 'required', messages: [{ role: 'user', content: 'Weather in Paris?' }] }) });
  if (r.status !== 200) { expect(r.status >= 400 && r.status < 500, 'status ' + r.status); checkOaiError(r, 'refusal'); throw new Skip('refused with ' + r.status); }
  const m = json(r).choices[0];
  checkToolCalls(m.message.tool_calls, 'tool_calls');
  expectEq(m.finish_reason, 'tool_calls', 'finish_reason');
});
kase('oai_json_mode', 'OpenAI SDK, Continue', 'response_format json_object: the answer parses as JSON, or a well-formed refusal', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { max_tokens: 64, response_format: { type: 'json_object' }, messages: [{ role: 'system', content: 'Answer with a JSON object.' }, { role: 'user', content: 'Give a colour as {"colour": "..."}' }] }) });
  if (r.status !== 200) { expect(r.status >= 400 && r.status < 500, 'status ' + r.status); checkOaiError(r, 'refusal'); throw new Skip('refused with ' + r.status); }
  const b = json(r);
  if (b.choices[0].finish_reason === 'length') throw new Skip('cut by max_tokens');
  try { JSON.parse(b.choices[0].message.content); } catch (e) { fail('json_object answer is not JSON: ' + b.choices[0].message.content.slice(0, 80)); }
});
kase('oai_unknown_model', 'OpenAI SDK', 'an unknown model: a 4xx with an OpenAI error body', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: OAI(c, { model: 'no-such-model-' + Date.now() + '.gguf' }) });
  expect(r.status >= 400 && r.status < 500, 'status ' + r.status);
  checkOaiError(r, 'unknown model');
});
kase('oai_bad_json', 'every client', 'an invalid body: 400 with an OpenAI error body', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { raw: '{"model": ' });
  expect(r.status >= 400 && r.status < 500, 'status ' + r.status);
  checkOaiError(r, 'bad json');
});
kase('oai_no_messages', 'every client', 'no messages: 400 with an OpenAI error body', async (c) => {
  const r = await request(c, 'POST', '/v1/chat/completions', { json: { model: c.model } });
  expect(r.status >= 400 && r.status < 500, 'status ' + r.status);
  checkOaiError(r, 'no messages');
});

// ---- legacy completions and FIM (Continue autocomplete)
kase('oai_completions', 'Continue (autocomplete), OpenAI SDK', 'POST /v1/completions: object "text_completion", choices[0].text', async (c) => {
  const r = await request(c, 'POST', '/v1/completions', { json: { model: c.model, prompt: 'The capital of France is', max_tokens: 8, temperature: 0 } });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.object, 'text_completion', 'object');
  expectEq(typeof b.choices[0].text, 'string', 'choices[0].text');
  expect(FINISH.includes(b.choices[0].finish_reason), 'finish_reason ' + b.choices[0].finish_reason);
  expect(isObj(b.usage) && Number.isInteger(b.usage.prompt_tokens), 'usage');
});
kase('oai_completions_stream', 'Continue (autocomplete)', 'streamed /v1/completions: text chunks, [DONE]', async (c) => {
  const r = await request(c, 'POST', '/v1/completions', { json: { model: c.model, prompt: 'def add(a, b):\n    return', max_tokens: 8, stream: true, stop: ['\n\n'] } });
  expectEq(r.status, 200, 'status');
  const ev = sse(r.text);
  expectEq(ev[ev.length - 1].data, '[DONE]', 'the last data line');
  const first = JSON.parse(ev[0].data);
  expectEq(first.object, 'text_completion', 'chunk object');
  expectEq(typeof first.choices[0].text, 'string', 'chunk text');
});
kase('oai_fim', 'Continue (autocomplete), Codestral-style FIM', '/v1/completions with prompt + suffix (fill in the middle)', async (c) => {
  const r = await request(c, 'POST', '/v1/completions', { json: { model: c.model, prompt: 'def add(a, b):\n    ', suffix: '\n\nprint(add(1, 2))\n', max_tokens: 16, temperature: 0 } });
  if (r.status !== 200) { expect(r.status >= 400 && r.status < 500, 'status ' + r.status); checkOaiError(r, 'refusal'); throw new Skip('the model has no FIM format: ' + JSON.parse(r.text).error.message.slice(0, 80)); }
  expectEq(typeof json(r).choices[0].text, 'string', 'choices[0].text');
});
kase('oai_embeddings', 'Continue (indexing), OpenAI SDK', '/v1/embeddings: data[].embedding array of numbers, or a well-formed refusal', async (c) => {
  const r = await request(c, 'POST', '/v1/embeddings', { json: { model: c.model, input: ['hello', 'world'] } });
  if (r.status !== 200) { expect(r.status >= 400 && r.status < 500, 'status ' + r.status); checkOaiError(r, 'refusal'); throw new Skip('no embedding model loaded: ' + JSON.parse(r.text).error.message.slice(0, 80)); }
  const b = json(r);
  expectEq(b.object, 'list', 'object');
  expectEq(b.data.length, 2, 'data length');
  for (let i = 0; i < 2; i++) { expectEq(b.data[i].index, i, 'index'); expect(Array.isArray(b.data[i].embedding) && b.data[i].embedding.every((x) => typeof x === 'number'), 'embedding'); }
});

// ---- OpenAI Responses (Codex)
kase('resp_basic', 'Codex, OpenAI SDK (responses)', 'POST /v1/responses: object "response", status, output[] message with output_text, usage', async (c) => {
  const r = await request(c, 'POST', '/v1/responses', { json: { model: c.model, input: 'Say hi.', max_output_tokens: 24, instructions: 'Be terse.' } });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.object, 'response', 'object');
  expect(['completed', 'incomplete'].includes(b.status), 'status field ' + b.status);
  const msg = (b.output || []).find((o) => o.type === 'message');
  expect(msg, 'no output item of type message');
  expectEq(msg.role, 'assistant', 'message role');
  const part = (msg.content || []).find((p) => p.type === 'output_text');
  expect(part && typeof part.text === 'string', 'no content part of type output_text');
  expect(isObj(b.usage) && Number.isInteger(b.usage.input_tokens) && Number.isInteger(b.usage.output_tokens), 'usage.input_tokens/output_tokens');
});
kase('resp_items', 'Codex', 'input as a list of items (message with input_text parts, function_call and function_call_output)', async (c) => {
  const body = { model: c.model, max_output_tokens: 24, tools: [{ type: 'function', name: 'get_weather', description: 'Weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } }], input: [
    { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'Weather in Paris?' }] },
    { type: 'function_call', call_id: 'call_1', name: 'get_weather', arguments: '{"city":"Paris"}' },
    { type: 'function_call_output', call_id: 'call_1', output: '18 C' },
  ] };
  const r = await request(c, 'POST', '/v1/responses', { json: body });
  expectEq(r.status, 200, 'status');
  expectEq(json(r).object, 'response', 'object');
});
kase('resp_stream', 'Codex, OpenAI SDK (responses)', 'streamed /v1/responses: named events, response.created first, output_text.delta, response.completed last', async (c) => {
  const r = await request(c, 'POST', '/v1/responses', { json: { model: c.model, input: 'Say hi.', max_output_tokens: 24, stream: true } });
  expectEq(r.status, 200, 'status');
  expect(ctype(r).startsWith('text/event-stream'), 'content-type is ' + ctype(r));
  const ev = sse(r.text).filter((e) => e.data !== '[DONE]');
  expect(ev.length >= 3, 'fewer than 3 events');
  for (const e of ev) { const d = JSON.parse(e.data); expectEq(e.event, d.type, 'the event: name must equal data.type'); }
  expectEq(ev[0].event, 'response.created', 'first event');
  expect(ev.some((e) => e.event === 'response.output_text.delta'), 'no response.output_text.delta event');
  expectEq(ev[ev.length - 1].event, 'response.completed', 'last event');
  const seq = ev.map((e) => JSON.parse(e.data).sequence_number).filter((n) => n !== undefined);
  for (let i = 1; i < seq.length; i++) expect(seq[i] > seq[i - 1], 'sequence_number does not increase');
});

// ---- Anthropic messages
const ANT = { 'anthropic-version': '2023-06-01' };
kase('ant_models', 'Anthropic SDK, Claude-style clients', 'GET /v1/models with anthropic-version: {data:[{type:"model", id}], has_more}', async (c) => {
  const r = await request(c, 'GET', '/v1/models', { auth: 'x-api-key', headers: ANT });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expect(Array.isArray(b.data) && b.data.length > 0, 'data is empty');
  expectEq(b.data[0].type, 'model', 'data[0].type');
  expectEq(typeof b.data[0].id, 'string', 'data[0].id');
  expectEq(typeof b.has_more, 'boolean', 'has_more');
});
kase('ant_message', 'Anthropic SDK', 'POST /v1/messages (x-api-key, anthropic-version): type "message", content[] text, stop_reason, usage', async (c) => {
  const r = await request(c, 'POST', '/v1/messages', { auth: 'x-api-key', headers: ANT, json: { model: c.model, max_tokens: 24, system: [{ type: 'text', text: 'Be terse.' }], messages: [{ role: 'user', content: [{ type: 'text', text: 'Say hi.' }] }] } });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.type, 'message', 'type');
  expectEq(b.role, 'assistant', 'role');
  expect(typeof b.id === 'string', 'id');
  expect(Array.isArray(b.content) && b.content.length > 0, 'content is empty');
  expect(b.content.some((p) => p.type === 'text' && typeof p.text === 'string'), 'no text block');
  expect(['end_turn', 'max_tokens', 'stop_sequence', 'tool_use'].includes(b.stop_reason), 'stop_reason ' + b.stop_reason);
  expect(isObj(b.usage) && Number.isInteger(b.usage.input_tokens) && Number.isInteger(b.usage.output_tokens), 'usage');
});
kase('ant_stream', 'Anthropic SDK', 'streamed /v1/messages: event names equal data.type, the documented order, ping allowed', async (c) => {
  const r = await request(c, 'POST', '/v1/messages', { auth: 'x-api-key', headers: ANT, json: { model: c.model, max_tokens: 24, stream: true, messages: [{ role: 'user', content: 'Say hi.' }] } });
  expectEq(r.status, 200, 'status');
  expect(ctype(r).startsWith('text/event-stream'), 'content-type is ' + ctype(r));
  const ev = sse(r.text);
  const names = [];
  for (const e of ev) { const d = JSON.parse(e.data); expectEq(e.event, d.type, 'the event: name must equal data.type'); names.push(e.event); }
  const real = names.filter((n) => n !== 'ping');
  expectEq(real[0], 'message_start', 'first event');
  expectEq(real[real.length - 1], 'message_stop', 'last event');
  expectEq(real[real.length - 2], 'message_delta', 'event before message_stop');
  const start = real.indexOf('content_block_start'), stop = real.lastIndexOf('content_block_stop');
  expect(start > 0 && stop > start, 'content_block_start/stop missing or misordered');
  expect(real.slice(start, stop + 1).every((n) => n.startsWith('content_block_')), 'a non-block event between content_block_start and content_block_stop');
  const md = JSON.parse(ev.find((e) => e.event === 'message_delta').data);
  expect(md.delta && md.delta.stop_reason, 'message_delta.delta.stop_reason');
  expect(md.usage && Number.isInteger(md.usage.output_tokens), 'message_delta.usage.output_tokens');
  const delta = ev.map((e) => JSON.parse(e.data)).find((d) => d.type === 'content_block_delta');
  if (delta) expect(['text_delta', 'thinking_delta', 'input_json_delta', 'signature_delta'].includes(delta.delta.type), 'delta type ' + delta.delta.type);
});
kase('ant_count', 'Anthropic SDK, Claude-style clients', 'POST /v1/messages/count_tokens: {input_tokens: integer}', async (c) => {
  const r = await request(c, 'POST', '/v1/messages/count_tokens', { auth: 'x-api-key', headers: ANT, json: { model: c.model, messages: [{ role: 'user', content: 'Say hi.' }] } });
  expectEq(r.status, 200, 'status');
  expect(Number.isInteger(json(r).input_tokens), 'input_tokens is not an integer');
});
kase('ant_error', 'Anthropic SDK', 'an error on /v1/messages has the Anthropic shape {type:"error", error:{type, message}}', async (c) => {
  const r = await request(c, 'POST', '/v1/messages', { auth: 'x-api-key', headers: ANT, json: { model: c.model, messages: [] } });
  expect(r.status >= 400 && r.status < 500, 'status ' + r.status);
  const b = json(r);
  expectEq(b.type, 'error', 'type');
  expect(isObj(b.error) && typeof b.error.type === 'string' && typeof b.error.message === 'string', 'error.type/error.message');
});

// ---- Ollama
kase('oll_tags', 'Ollama clients, Open WebUI, Continue (ollama provider)', 'GET /api/tags: {models:[{name, model}]}', async (c) => {
  const r = await request(c, 'GET', '/api/tags');
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expect(Array.isArray(b.models), 'models is not an array');
  for (const m of b.models) { expectEq(typeof m.name, 'string', 'models[].name'); expectEq(typeof m.model, 'string', 'models[].model'); }
});
kase('oll_version', 'Ollama clients, Open WebUI', 'GET /api/version: {version: string}', async (c) => {
  const r = await request(c, 'GET', '/api/version');
  expectEq(r.status, 200, 'status');
  expectEq(typeof json(r).version, 'string', 'version');
});
kase('oll_chat_stream', 'Ollama clients, Open WebUI, Continue', 'POST /api/chat streams NDJSON by default: message.content lines, a last line with done:true, done_reason and counts', async (c) => {
  const r = await request(c, 'POST', '/api/chat', { json: { model: c.model, messages: [{ role: 'user', content: 'Say hi.' }], options: { num_predict: 16 } } });
  expectEq(r.status, 200, 'status');
  expect(ctype(r).includes('ndjson') || ctype(r).includes('json'), 'content-type is ' + ctype(r));
  const lines = ndjson(r.text);
  expect(lines.length >= 2, 'a stream must have more than one line');
  for (const l of lines.slice(0, -1)) { expectEq(l.done, false, 'done of a middle line'); expectEq(l.message.role, 'assistant', 'message.role'); expectEq(typeof l.message.content, 'string', 'message.content'); }
  const last = lines[lines.length - 1];
  expectEq(last.done, true, 'done of the last line');
  expect(typeof last.done_reason === 'string', 'done_reason');
  expect(Number.isInteger(last.eval_count) && Number.isInteger(last.prompt_eval_count), 'eval_count/prompt_eval_count');
  expect(typeof last.created_at === 'string' && typeof last.model === 'string', 'created_at/model');
});
kase('oll_chat_once', 'Ollama clients (stream:false)', 'POST /api/chat with stream:false: ONE JSON object with done:true', async (c) => {
  const r = await request(c, 'POST', '/api/chat', { json: { model: c.model, stream: false, messages: [{ role: 'user', content: 'Say hi.' }], options: { num_predict: 16 } } });
  expectEq(r.status, 200, 'status');
  const b = json(r);
  expectEq(b.done, true, 'done');
  expectEq(b.message.role, 'assistant', 'message.role');
  expectEq(typeof b.message.content, 'string', 'message.content');
});
kase('oll_generate', 'Ollama clients, Continue (ollama autocomplete)', 'POST /api/generate streams NDJSON with a "response" field and a final done:true', async (c) => {
  const r = await request(c, 'POST', '/api/generate', { json: { model: c.model, prompt: 'The capital of France is', options: { num_predict: 8 } } });
  expectEq(r.status, 200, 'status');
  const lines = ndjson(r.text);
  for (const l of lines) expectEq(typeof l.response, 'string', 'response');
  expectEq(lines[lines.length - 1].done, true, 'done of the last line');
});
kase('oll_error', 'Ollama clients', 'an unknown model: a 4xx with {"error": "<text>"}', async (c) => {
  const r = await request(c, 'POST', '/api/chat', { json: { model: 'no-such-model-' + Date.now(), stream: false, messages: [{ role: 'user', content: 'hi' }] } });
  expect(r.status >= 400 && r.status < 500, 'status ' + r.status);
  expectEq(typeof json(r).error, 'string', 'error must be a string');
});

// ------------------------------------------------------------------------------------------------ runner
function isLoopbackBase(base) {
  let u;
  try { u = new URL(base); } catch (e) { return false; }
  return u.protocol === 'http:' && (u.hostname === '127.0.0.1' || u.hostname === 'localhost' || u.hostname === '[::1]') && !!u.port;
}

/** Runs the cases and returns [{id, status:'PASS'|'FAIL'|'SKIP', note}]. */
async function runAll(opts) {
  if (!isLoopbackBase(opts.base)) throw new Error('the base URL must be http://127.0.0.1:<port> (loopback only)');
  const ctx = { base: opts.base.replace(/\/+$/, ''), key: opts.key, model: opts.model, timeoutMs: (opts.timeout || 300) * 1000 };
  const re = opts.only ? new RegExp(opts.only) : null;
  const out = [];
  for (const k of CASES) {
    if (re && !re.test(k.id)) continue;
    try { await k.fn(ctx); out.push({ id: k.id, status: 'PASS', note: '' }); }
    catch (e) { out.push(e instanceof Skip ? { id: k.id, status: 'SKIP', note: e.message } : { id: k.id, status: 'FAIL', note: e.message }); }
  }
  return out;
}

function main() {
  const a = process.argv.slice(2);
  const o = {};
  for (let i = 0; i < a.length; i++) {
    if (a[i] === '--list') o.list = true;
    else if (a[i].startsWith('--') && i + 1 < a.length) { o[a[i].slice(2)] = a[++i]; }
  }
  if (o.list) { for (const k of CASES) console.log(k.id.padEnd(22) + ' [' + k.clients + '] ' + k.title); return; }
  if (!o.base || !o.key || !o.model) { console.log('usage: node tools/clients-conformance.js --base http://127.0.0.1:<port> --key <api key> --model <id> [--only <regex>] [--timeout <s>] [--list]'); process.exit(2); }
  if (!isLoopbackBase(o.base)) { console.log('refused: the base URL must be http://127.0.0.1:<port> (loopback only)'); process.exit(2); }
  runAll({ base: o.base, key: o.key, model: o.model, only: o.only, timeout: o.timeout ? Number(o.timeout) : 300 }).then((res) => {
    for (const r of res) console.log(r.status + '  ' + r.id + (r.note ? '  -- ' + r.note : ''));
    const n = (s) => res.filter((r) => r.status === s).length;
    console.log('\n' + n('PASS') + ' passed, ' + n('FAIL') + ' failed, ' + n('SKIP') + ' skipped (a skip is a capability the loaded model lacks, refused with a well-formed error).');
    process.exit(n('FAIL') ? 1 : 0);
  }).catch((e) => { console.log('error: ' + e.message); process.exit(2); });
}

module.exports = { runAll, CASES, sse, isLoopbackBase };
if (require.main === module) main();
