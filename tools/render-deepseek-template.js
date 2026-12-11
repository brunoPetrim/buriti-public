// Offline reference renderer of the two DeepSeek-R1 chat templates (hand transcription of the Jinja in the tokenizer_config.json of
// deepseek-ai/DeepSeek-R1-Distill-Qwen-7B ("jan", January 2025) and deepseek-ai/DeepSeek-R1-0528-Qwen3-8B ("r0528")), tool calls omitted.
// Usage: node tools/render-deepseek-template.js   (prints JSON {name: {jan, r0528}}; the Rust tests in tokenizer.rs hold the same strings).
// It reads no network and runs no third-party code.
const BOS = '<｜begin▁of▁sentence｜>', EOS = '<｜end▁of▁sentence｜>';
const U = '<｜User｜>', A = '<｜Assistant｜>';
const cut = (c) => (c.includes('</think>') ? c.split('</think>').slice(-1)[0] : c);

// Jan 2025 (R1-Distill-Qwen-7B): the LAST system message; every answer carries its own <A>; generation prompt = <A><think>\n.
function jan(messages, add_generation_prompt = true) {
  let sys = '';
  for (const m of messages) if (m.role === 'system') sys = m.content;
  let out = BOS + sys;
  for (const m of messages) {
    if (m.role === 'user') out += U + m.content;
    if (m.role === 'assistant') out += A + cut(m.content) + EOS;
  }
  if (add_generation_prompt) out += A + '<think>\n';
  return out;
}

// 0528 (R1-0528-Qwen3-8B): ALL system messages joined with a blank line; every user turn closes with <A>; an answer is the bare text
// (no <A> of its own); generation prompt = <A> only when the last user/assistant message is not a user (and no think prefix).
function r0528(messages, add_generation_prompt = true) {
  let sys = '', first = true;
  for (const m of messages) if (m.role === 'system') { sys += first ? m.content : '\n\n' + m.content; first = false; }
  let out = BOS + sys, lastUser = false;
  for (const m of messages) {
    if (m.role === 'user') { lastUser = true; out += U + m.content + A; }
    if (m.role === 'assistant') { lastUser = false; out += cut(m.content) + EOS; }
  }
  if (add_generation_prompt && !lastUser) out += A;
  return out;
}

const convs = {
  plain: [{ role: 'user', content: 'Hi' }],
  system: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Hi' }],
  empty_system: [{ role: 'system', content: '' }, { role: 'user', content: 'Hi' }],
  two_systems: [{ role: 'system', content: 'A' }, { role: 'system', content: 'B' }, { role: 'user', content: 'Hi' }],
  multi_turn_think: [
    { role: 'user', content: 'Q1' }, { role: 'assistant', content: '<think>reasoning</think>\n\nAnswer1' }, { role: 'user', content: 'Q2' }],
  two_users: [{ role: 'user', content: 'a' }, { role: 'user', content: 'b' }],
  ends_with_assistant: [{ role: 'user', content: 'Q' }, { role: 'assistant', content: 'R' }],
};
const res = {};
for (const [k, v] of Object.entries(convs)) res[k] = { jan: jan(v), r0528: r0528(v) };
console.log(JSON.stringify(res, null, 1));
