'use strict';
// Tests of tools/clients-conformance.js against a FAKE server (node standard library, a free loopback port; no Buriti, no model, no client).
// A good fake must pass every case; a bad fake that breaks ONE rule must fail the case that guards it (the suite has teeth).
// Planted bugs: BURITI_PLANT_A35_CLIENTS=<n> switches defect n on in the "good" fake, so the first test must then fail.
const test = require('node:test');
const assert = require('node:assert');
const http = require('http');
const { runAll, CASES, sse, isLoopbackBase } = require('./clients-conformance.js');

const PLANT = Number(process.env.BURITI_PLANT_A35_CLIENTS || 0);
const KEY = 'sk-buriti-test-key';
const MODEL = 'fake-model.gguf';

// defect id -> the case that must catch it
const BUGS = {
  1: 'oai_stream', 2: 'oai_stream_usage', 3: 'oai_stream', 4: 'oai_stream', 5: 'oai_tools_auto', 6: 'oai_tools_auto',
  7: 'oai_unknown_model', 8: 'oai_auth_missing', 9: 'oai_xapikey', 10: 'ant_stream', 11: 'ant_stream', 12: 'oll_chat_stream',
  13: 'oll_chat_stream', 14: 'oai_nocors', 15: 'resp_basic', 16: 'oai_completions', 17: 'oai_parts', 18: 'oai_models',
  19: 'ant_error', 20: 'oai_length', 21: 'oll_tags', 22: 'resp_stream', 23: 'ant_count', 24: 'oai_tool_loop_parts',
  25: 'oai_tools_stream', 26: 'oai_stream_usage', 27: 'oll_chat_once', 28: 'oai_chat',
};
function planted(n) { return PLANT === n; }

function send(res, status, obj, headers) {
  const body = typeof obj === 'string' ? obj : JSON.stringify(obj);
  res.writeHead(status, Object.assign({ 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) }, headers || {}));
  res.end(body);
}
const oaiErr = (res, status, msg, bug7) => send(res, status, bug7 ? { error: msg } : { error: { message: msg, type: 'invalid_request_error', param: null, code: null } });

/** Builds the fake server; `bugs` is a Set of defect ids (the good fake has none, or the one of the PLANT variable). */
function makeFake(bugs) {
  const bug = (n) => bugs.has(n) || planted(n);
  const TOOLS_REPLY = (body) => !!(body.tools && body.tools.length && body.tool_choice !== 'none');
  const call = (args) => [{ id: 'call_abc', type: 'function', function: { name: 'get_weather', arguments: args } }];
  return http.createServer((req, res) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      const path = req.url.split('?')[0];
      const h = req.headers;
      const viaKey = h['authorization'] === 'Bearer ' + KEY || (!bug(9) && h['x-api-key'] === KEY);
      if (!viaKey && !bug(8)) return oaiErr(res, 401, 'API key missing or incorrect');
      const extra = bug(14) ? { 'access-control-allow-origin': '*' } : {};
      const anth = h['anthropic-version'] !== undefined;
      let body = {};
      if (req.method === 'POST') { try { body = JSON.parse(raw); } catch (e) { return path.startsWith('/api/') ? send(res, 400, { error: 'bad json' }) : oaiErr(res, 400, 'invalid JSON', bug(7)); } }
      if (req.method === 'GET' && path === '/v1/models') {
        if (anth) return send(res, 200, { data: [{ type: 'model', id: MODEL, display_name: MODEL, created_at: '2026-01-01T00:00:00Z' }], has_more: false, first_id: MODEL, last_id: MODEL });
        const b = { data: [{ id: MODEL, object: 'model', created: 1, owned_by: 'buriti' }] };
        if (!bug(18)) b.object = 'list';
        return send(res, 200, b, extra);
      }
      if (req.method === 'GET' && path === '/api/tags') return send(res, 200, { models: [bug(21) ? { model: MODEL } : { name: MODEL, model: MODEL }] });
      if (req.method === 'GET' && path === '/api/version') return send(res, 200, { version: '0.0.0' });
      if (req.method === 'POST' && path === '/v1/chat/completions') return chat(res, body);
      if (req.method === 'POST' && path === '/v1/completions') return completions(res, body);
      if (req.method === 'POST' && path === '/v1/embeddings') return oaiErr(res, 400, 'no embedding model is loaded');
      if (req.method === 'POST' && path === '/v1/responses') return responses(res, body);
      if (req.method === 'POST' && path === '/v1/messages') return messages(res, body);
      if (req.method === 'POST' && path === '/v1/messages/count_tokens') return bug(23) ? send(res, 404, { type: 'error', error: { type: 'not_found_error', message: 'no' } }) : send(res, 200, { input_tokens: 5 });
      if (req.method === 'POST' && path === '/api/chat') return ollamaChat(res, body);
      if (req.method === 'POST' && path === '/api/generate') return ollamaGenerate(res, body);
      return oaiErr(res, 404, 'not found');
    });
  });

  function modelOk(res, body, ollama) {
    if (body.model !== MODEL) { if (ollama) send(res, 404, { error: 'model not found' }); else oaiErr(res, 404, 'model not found', bug(7)); return false; }
    return true;
  }
  function sseHead(res, extra) { res.writeHead(200, Object.assign({ 'content-type': 'text/event-stream', 'cache-control': 'no-cache' }, extra || {})); }
  function chunk(delta, fin, usage) {
    const k = { id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: MODEL, choices: [{ index: 0, delta, finish_reason: fin || null }] };
    if (usage) k.usage = usage;
    return 'data: ' + JSON.stringify(k) + '\n\n';
  }
  function chat(res, body) {
    if (!modelOk(res, body, false)) return;
    if (!Array.isArray(body.messages) || !body.messages.length) return oaiErr(res, 400, 'messages is required', bug(7));
    for (const m of body.messages) {
      if (Array.isArray(m.content) && m.role !== 'tool' && bug(17)) return oaiErr(res, 400, 'content must be a string');
      if (Array.isArray(m.content) && m.role === 'tool' && bug(24)) return oaiErr(res, 400, 'tool content must be a string');
    }
    const usage = { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10 };
    const wantTools = TOOLS_REPLY(body);
    const long = typeof body.messages[body.messages.length - 1].content === 'string' && /long story/.test(body.messages[body.messages.length - 1].content);
    const length = long && body.max_tokens === 1;
    if (!body.stream) {
      const msg = { role: 'assistant', content: body.response_format ? '{"colour":"red"}' : 'Hi!' };
      let fin = length ? 'length' : 'stop';
      if (length && bug(20)) fin = 'stop';
      if (wantTools && body.messages.length <= 1) { msg.content = null; msg.tool_calls = call(bug(5) ? { city: 'Paris' } : '{"city":"Paris"}'); fin = bug(6) ? 'stop' : 'tool_calls'; }
      const u = length ? { prompt_tokens: 7, completion_tokens: 1, total_tokens: 8 } : usage;
      if (bug(28)) u.total_tokens = 99;
      return send(res, 200, { id: 'chatcmpl-1', object: 'chat.completion', created: 1, model: MODEL, choices: [{ index: 0, message: msg, finish_reason: fin }], usage: u });
    }
    sseHead(res);
    const withUsage = body.stream_options && body.stream_options.include_usage;
    if (wantTools && body.messages.length <= 1) {
      res.write(chunk(bug(4) ? {} : { role: 'assistant', content: null }));
      res.write(chunk({ tool_calls: [Object.assign({ index: bug(25) ? undefined : 0 }, { id: 'call_abc', type: 'function', function: { name: 'get_weather', arguments: '' } })] }));
      res.write(chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }));
      res.write(chunk({ tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }] }));
      res.write(chunk({}, 'tool_calls'));
    } else {
      res.write(chunk(bug(4) ? { content: '' } : { role: 'assistant', content: '' }));
      res.write(chunk({ content: 'Hi' }));
      res.write(chunk({ content: '!' }));
      res.write(chunk({}, length ? 'length' : 'stop', bug(3) ? usage : undefined));
    }
    if (withUsage && !bug(2)) res.write('data: ' + JSON.stringify({ id: 'chatcmpl-1', object: 'chat.completion.chunk', created: 1, model: MODEL, choices: [], usage: bug(26) ? { prompt_tokens: 'x' } : usage }) + '\n\n');
    if (!bug(1)) res.write('data: [DONE]\n\n');
    res.end();
  }
  function completions(res, body) {
    if (!modelOk(res, body, false)) return;
    const text = { id: 'cmpl-1', object: 'text_completion', created: 1, model: MODEL, choices: [{ index: 0, [bug(16) ? 'txt' : 'text']: ' Paris', finish_reason: 'stop', logprobs: null }], usage: { prompt_tokens: 4, completion_tokens: 2, total_tokens: 6 } };
    if (!body.stream) return send(res, 200, text);
    sseHead(res);
    res.write('data: ' + JSON.stringify(Object.assign({}, text, { usage: undefined })) + '\n\n');
    res.write('data: [DONE]\n\n');
    res.end();
  }
  function responses(res, body) {
    if (!modelOk(res, body, false)) return;
    const item = { id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: bug(15) ? 'text' : 'output_text', text: 'Hi!', annotations: [] }] };
    const resp = { id: 'resp_1', object: 'response', created_at: 1, status: 'completed', model: MODEL, output: [item], usage: { input_tokens: 5, output_tokens: 2, total_tokens: 7 } };
    if (!body.stream) return send(res, 200, resp);
    sseHead(res);
    let seq = 0;
    const ev = (type, extra) => res.write('event: ' + type + '\ndata: ' + JSON.stringify(Object.assign({ type, sequence_number: seq++ }, extra)) + '\n\n');
    ev('response.created', { response: Object.assign({}, resp, { status: 'in_progress', output: [] }) });
    ev('response.output_item.added', { output_index: 0, item: Object.assign({}, item, { content: [] }) });
    ev('response.output_text.delta', { item_id: 'msg_1', output_index: 0, content_index: 0, delta: 'Hi!' });
    ev('response.output_text.done', { item_id: 'msg_1', output_index: 0, content_index: 0, text: 'Hi!' });
    if (!bug(22)) ev('response.completed', { response: resp });
    res.end();
  }
  function messages(res, body) {
    const aerr = (status, msg) => send(res, status, bug(19) ? { error: msg } : { type: 'error', error: { type: 'invalid_request_error', message: msg } });
    if (body.model !== MODEL) return aerr(404, 'model not found');
    if (!Array.isArray(body.messages) || !body.messages.length) return aerr(400, 'messages: at least one message is required');
    const msg = { id: 'msg_1', type: 'message', role: 'assistant', model: MODEL, content: [{ type: 'text', text: 'Hi!' }], stop_reason: 'end_turn', stop_sequence: null, usage: { input_tokens: 5, output_tokens: 2 } };
    if (!body.stream) return send(res, 200, msg);
    sseHead(res);
    const ev = (type, d) => res.write('event: ' + (bug(10) && type === 'content_block_delta' ? 'delta' : type) + '\ndata: ' + JSON.stringify(Object.assign({ type }, d)) + '\n\n');
    ev('message_start', { message: Object.assign({}, msg, { content: [], stop_reason: null, usage: { input_tokens: 5, output_tokens: 0 } }) });
    ev('ping', {});
    ev('content_block_start', { index: 0, content_block: { type: 'text', text: '' } });
    ev('content_block_delta', { index: 0, delta: { type: 'text_delta', text: 'Hi!' } });
    ev('content_block_stop', { index: 0 });
    ev('message_delta', { delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 2 } });
    if (!bug(11)) ev('message_stop', {});
    res.end();
  }
  function nd(res, lines) {
    const type = bug(13) ? 'text/plain' : 'application/x-ndjson';
    const text = bug(13) ? JSON.stringify(lines, null, 1) : lines.map((l) => JSON.stringify(l)).join('\n') + '\n';
    res.writeHead(200, { 'content-type': type });
    res.end(text);
  }
  function ollamaChat(res, body) {
    if (!modelOk(res, body, true)) return;
    const base = { model: MODEL, created_at: '2026-01-01T00:00:00Z' };
    const fin = Object.assign({}, base, { message: { role: 'assistant', content: '' }, done: true, done_reason: 'stop', prompt_eval_count: 5, eval_count: 2, total_duration: 1 });
    if (body.stream === false) return send(res, 200, bug(27) ? Object.assign({}, fin, { done: false }) : Object.assign({}, fin, { message: { role: 'assistant', content: 'Hi!' } }));
    const lines = [Object.assign({}, base, { message: { role: 'assistant', content: 'Hi' }, done: false }), Object.assign({}, base, { message: { role: 'assistant', content: '!' }, done: false }), fin];
    if (bug(12)) delete fin.done;
    nd(res, lines);
  }
  function ollamaGenerate(res, body) {
    if (!modelOk(res, body, true)) return;
    const base = { model: MODEL, created_at: '2026-01-01T00:00:00Z' };
    nd(res, [Object.assign({}, base, { response: ' Paris', done: false }), Object.assign({}, base, { response: '', done: true, done_reason: 'stop' })]);
  }
}

function listen(srv) { return new Promise((r) => srv.listen(0, '127.0.0.1', () => r(srv.address().port))); }
async function runWith(bugs, extra) {
  const srv = makeFake(new Set(bugs));
  const port = await listen(srv);
  try { return await runAll(Object.assign({ base: 'http://127.0.0.1:' + port, key: KEY, model: MODEL, timeout: 10 }, extra || {})); }
  finally { srv.close(); }
}
const failed = (rs) => rs.filter((r) => r.status === 'FAIL');

test('the good fake passes every case (a planted defect makes this fail)', async () => {
  const rs = await runWith([]);
  assert.strictEqual(rs.length, CASES.length);
  const bad = failed(rs).map((r) => r.id + ': ' + r.note);
  assert.deepStrictEqual(bad, []);
  // the only capability the fake lacks is an embedding model: a well-formed refusal is a SKIP with a note, never a silent pass
  assert.deepStrictEqual(rs.filter((r) => r.status === 'SKIP').map((r) => r.id), ['oai_embeddings']);
});

test('every defect of the table is caught by the case that guards it', async () => {
  for (const [n, id] of Object.entries(BUGS)) {
    const rs = await runWith([Number(n)]);
    const hit = rs.find((r) => r.id === id);
    assert.ok(hit, 'unknown case ' + id);
    assert.strictEqual(hit.status, 'FAIL', 'defect ' + n + ' was not caught by ' + id + ' (' + hit.status + ' ' + hit.note + ')');
  }
});

test('a defect fails only what it breaks (the other cases keep passing)', async () => {
  const rs = await runWith([14]);
  assert.deepStrictEqual(failed(rs).map((r) => r.id), ['oai_nocors']);
});

test('every case has an id, a client list and a title; ids are unique', () => {
  const ids = new Set();
  for (const k of CASES) { assert.ok(k.id && k.clients && k.title, k.id); assert.ok(!ids.has(k.id), 'duplicate ' + k.id); ids.add(k.id); }
  for (const id of Object.values(BUGS)) assert.ok(ids.has(id), 'BUGS names an unknown case ' + id);
});

test('a non-loopback base is refused', async () => {
  assert.ok(isLoopbackBase('http://127.0.0.1:8421'));
  assert.ok(isLoopbackBase('http://localhost:8421'));
  for (const b of ['http://192.168.1.5:8421', 'http://example.com:80', 'https://127.0.0.1:8421', 'http://127.0.0.1', 'nonsense']) assert.ok(!isLoopbackBase(b), b);
  await assert.rejects(runAll({ base: 'http://192.168.1.5:8421', key: 'k', model: 'm' }), /loopback/);
});

test('the SSE reader treats comment lines as nothing and joins data lines', () => {
  const ev = sse(': buffering a tool call\n\nevent: a\ndata: {"x":1}\n\ndata: [DONE]\n\n');
  assert.deepStrictEqual(ev, [{ event: 'a', data: '{"x":1}' }, { event: null, data: '[DONE]' }]);
});

test('a wrong key and a missing server are reported as FAIL, not as a crash', async () => {
  const srv = makeFake(new Set());
  const port = await listen(srv);
  try {
    const rs = await runAll({ base: 'http://127.0.0.1:' + port, key: 'wrong', model: MODEL, timeout: 5, only: '^oai_models$' });
    assert.strictEqual(rs[0].status, 'FAIL');
  } finally { srv.close(); }
});
