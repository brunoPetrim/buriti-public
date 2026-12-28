#!/usr/bin/env node
// A DAY OF USE (ROADMAP 131 b): what a person and an editor do to the real program in a day, in about two minutes.
//   node tools/day-of-use.js --exe <buriti> --model <a.gguf> --second <b.gguf> [--dir <scratch folder>] [--out <file.json>] [--only <regex>]
//
// A long conversation that passes the context, a cancel in the middle, requests at the same time, a change of model and back, a tool call and its result,
// wrong keys and broken requests, the commands of the command line, a kill and a restart, and the memory at the end. The words of the answers are never judged,
// only that the same question gives the same answer (greedy) and that nothing breaks. The two models are linked (or copied) into a scratch data folder.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");
const D = require("./doors-lib.js");

const need = (ok, why) => { if (!ok) throw new Error(why); };
const user = (t) => [{ role: "user", content: t }];
const v1 = (app, p, body, o = {}) => app.json(body === undefined ? "GET" : "POST", p, body, { auth: false, key: app.key, timeoutMs: 90000, ...o });

// Resident memory of a process in MB (null = this system does not tell).
function residentMb(pid) {
  try {
    if (process.platform === "win32") {
      const t = execFileSync("tasklist", ["/FI", `PID eq ${pid}`, "/FO", "CSV", "/NH"], { encoding: "utf8", windowsHide: true });
      const last = (/"([^"]*)"\s*$/.exec(t.trim()) || [])[1] || "";
      const kb = parseInt(last.replace(/[^0-9]/g, ""), 10);
      return kb > 0 ? kb / 1024 : null;
    }
    return parseInt(execFileSync("ps", ["-o", "rss=", "-p", String(pid)], { encoding: "utf8" }).trim(), 10) / 1024 || null;
  } catch (_) { return null; }
}

const TOOLS = [{ type: "function", function: { name: "get_weather", description: "The weather of a city now", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } }];

async function main(o) {
  const R = { steps: [] };
  const names = [path.basename(o.model), path.basename(o.second)];
  D.L.rmrf(o.dir);
  const models = path.join(o.dir, "home", "models");
  fs.mkdirSync(models, { recursive: true });
  for (const f of [o.model, o.second]) { const to = path.join(models, path.basename(f)); try { fs.linkSync(f, to); } catch (_) { fs.copyFileSync(f, to); } }
  fs.writeFileSync(path.join(o.dir, "home", "settings.json"), JSON.stringify({ engine_kind: "native", processor: "cpu", model: names[0], model_path: "", ctx_size: 1024, idle_unload: "never", parallel: "2" }));
  const start = () => D.open({ exe: o.exe, model: names[0], base: o.dir, keep: true });
  let app = await start();
  const Q = "Name three rivers and one city on each.";
  let alone = null, mb0 = null;
  const step = async (name, f) => {
    if (o.only && !o.only.test(name)) return;
    const t0 = Date.now();
    let ok = true, detail = "";
    try { detail = (await f()) || ""; } catch (e) { ok = false; detail = String(e.message || e).slice(0, 500); }
    R.steps.push({ name, ok, detail, s: (Date.now() - t0) / 1000 });
    console.log(`${ok ? "PASS" : "FAIL"}  ${name} (${((Date.now() - t0) / 1000).toFixed(1)} s)${detail ? ": " + detail : ""}`);
  };
  const q = async (door = "page", opt) => { const a = await D.ask(app, door, user(Q), { maxTokens: 32, ...opt }); need(a.status === 200 && a.text, `status ${a.status} ${a.error || ""}`); return a.text; };
  try {
    await step("a first answer", async () => { alone = await q(); mb0 = residentMb(app.pid); return JSON.stringify(alone.slice(0, 60)); });
    if (!alone) alone = await q();

    await step("a long conversation that passes the context", async () => {
      const m = [{ role: "system", content: "Answer in one short sentence." }];
      let words = 0;
      for (let i = 0; i < 9; i++) {
        m.push({ role: "user", content: `Note ${i}: ` + Array(16).fill("the boats leave the river port before sunrise").join(", ") + `. What happens in note ${i}?` });
        const a = await D.ask(app, i % 2 ? "openai" : "page", m, { maxTokens: 24 });
        need(a.status === 200 && a.text, `turn ${i}: status ${a.status} ${a.error || "empty answer"}`);
        words += m[m.length - 1].content.split(" ").length;
        m.push({ role: "assistant", content: a.text });
      }
      need(words > 1024, "the conversation did not pass the context"); // one word is one token or more
      return `9 turns, over ${words} tokens in a context of 1024`;
    });

    await step("a cancel in the middle, then the next question", async () => {
      const c = new AbortController();
      let cancelled = false;
      const t = setTimeout(() => c.abort(), 1500);
      try { await D.ask(app, "openai", user("Write a very long story about a lighthouse."), { maxTokens: 400, signal: c.signal }); } catch (e) { cancelled = e.name === "AbortError"; }
      clearTimeout(t);
      need(cancelled, "the answer ended before the cancel");
      const t0 = Date.now(), again = await q();
      need(again === alone, "the answer after a cancel is different: " + JSON.stringify(again.slice(0, 90)));
      need(Date.now() - t0 < 6000, `the next answer took ${Date.now() - t0} ms: the cancelled one was still running`);
      return `next answer complete in ${Date.now() - t0} ms, same text`;
    });

    await step("four requests at the same time, through three doors", async () => {
      const got = await Promise.all([q("page"), q("openai"), q("anthropic"), q("page")]);
      const odd = got.filter((t) => t !== alone);
      need(!odd.length, `${odd.length} of 4 differ from the answer alone: ${JSON.stringify(odd[0] && odd[0].slice(0, 90))}`);
      return "4 of 4 equal to the answer alone";
    });

    await step("different questions at the same time do not mix", async () => {
      const qs = ["Count from 1 to 8.", "List the days of the week.", "Say hello in French, Spanish and Italian."], one = [];
      for (const x of qs) one.push((await D.ask(app, "openai", user(x), { maxTokens: 28 })).text);
      const both = await Promise.all(qs.map((x) => D.ask(app, "openai", user(x), { maxTokens: 28 })));
      both.forEach((b, i) => need(b.text === one[i], `question ${i} changed: ${JSON.stringify([one[i].slice(0, 70), b.text.slice(0, 70)])}`));
      return "3 of 3 equal to the answers alone";
    });

    await step("a change of model by its name, and back", async () => {
      const b = await v1(app, "/v1/chat/completions", { model: names[1], messages: user("Say hi."), max_tokens: 12, temperature: 0 });
      need(b.status === 200, `to the second model: HTTP ${b.status} ${b.text.slice(0, 200)}`);
      const ps = await app.json("GET", "/api/engine/status");
      const back = await D.ask(app, "openai", user(Q), { maxTokens: 32, model: names[0] });
      need(back.status === 200 && back.text === alone, `back to the first: ${back.status} ${JSON.stringify((back.text || back.error || "").slice(0, 90))}`);
      return `there and back, same answer (${ps.j && ps.j.state})`;
    });

    await step("a tool call and its result", async () => {
      const m = user("What is the weather in Paris? Use the tool.");
      const a = await v1(app, "/v1/chat/completions", { model: names[0], messages: m, tools: TOOLS, tool_choice: "required", max_tokens: 80, temperature: 0 });
      const call = a.j && a.j.choices && a.j.choices[0].message.tool_calls && a.j.choices[0].message.tool_calls[0];
      need(a.status === 200 && call, `HTTP ${a.status} ${a.text.slice(0, 250)}`);
      JSON.parse(call.function.arguments);
      const b = await v1(app, "/v1/chat/completions", { model: names[0], messages: [...m, a.j.choices[0].message, { role: "tool", tool_call_id: call.id, content: '{"temp_c": 19, "sky": "clear"}' }], tools: TOOLS, max_tokens: 40, temperature: 0 });
      need(b.status === 200 && b.j.choices[0].message, `after the result: HTTP ${b.status} ${b.text.slice(0, 250)}`);
      return `${call.function.name}(${call.function.arguments}), then ${JSON.stringify(String(b.j.choices[0].message.content || "a second call").slice(0, 60))}`;
    });

    await step("wrong keys and broken requests are refused, and nothing breaks", async () => {
      const chat = "/v1/chat/completions", body = { model: names[0], messages: user("hi"), max_tokens: 4 };
      const raw = async (t) => (await fetch(app.base + chat, { method: "POST", headers: { Authorization: "Bearer " + app.key, "content-type": "application/json" }, body: t })).status;
      const got = {
        "wrong key": (await v1(app, chat, body, { key: "wrong" })).status, "no key": (await v1(app, chat, body, { key: undefined })).status,
        "page without its token": (await app.json("GET", "/api/settings", undefined, { auth: false })).status,
        "not JSON": await raw("{oops"), "no messages": await raw("{}"), "unknown model": (await v1(app, chat, { ...body, model: "no-such-model" })).status,
        "temperature -5": (await v1(app, chat, { ...body, temperature: -5 })).status, "unknown address": (await v1(app, "/v1/nothing")).status,
      };
      const bad = Object.entries(got).filter(([, s]) => !(s >= 400 && s < 500));
      need(!bad.length, "not refused with a 4xx: " + JSON.stringify(bad));
      need((await q()) === alone, "the answer changed after the broken requests");
      return Object.entries(got).map(([k, s]) => `${k} ${s}`).join(", ");
    });

    await step("the commands of the command line", async () => {
      const C = [ // arguments, exit code, what must be there
        [["version"], 0, /\d+\.\d+\.\d+/], [["version", "--json"], 0, "json"], [["help"], 0, /quantize/], [["list"], 0, names[0]], [["list", "--json"], 0, "json"], [["ps"], 0, names[0]], [["ps", "--json"], 0, "json"],
        [["show", names[0]], 0, /./], [["show", names[0], "--json"], 0, "json"], [["config", "get"], 0, /ctx_size/], [["config", "get", "ctx_size"], 0, /1024/], [["config", "get", "no_such_key"], 2, /./],
        [["key"], 0, /./], [["key", "--show"], 0, app.key], [["doctor"], null, /./], [["doctor", "--json"], null, "json"], [["engine", "status", "--json"], 0, "json"], [["history"], 0, /./], [["search", "qwen", "--catalog", "--limit", "3"], 0, /qwen/i],
        [["quantize", names[1], "--estimate"], 0, /Q4_K_M/], [["lora", "list"], 0, /./], [["imatrix", "list"], 0, /./], [["run", names[0].toUpperCase().replace(".GGUF", ""), "Olá, tudo bem? Responda em português.", "--max-tokens", "8", "--temperature", "0"], 0, /./],
        [["nonsense"], 2, /./], [["show", "no-such-model"], 4, /./], [["run", "no-such-model", "x"], 4, /./], [["ps", "--port", "9"], 2, /./], [["ps", "--port", "1099"], 3, /./], [["config", "set", "ctx_size", "banana"], 2, /./], [["run"], 2, /./],
      ];
      const bad = [];
      const slow = [];
      for (const [args, code, want] of C) {
        const r = await D.cli(app, args, { timeoutMs: 30000 }), all = r.out + r.err, name = args.join(" ").replace(app.key, "<key>");
        if (r.late) bad.push(`${name}: no end in 30 s`);
        else if (code !== null && r.code !== code) bad.push(`${name}: exit ${r.code}, expected ${code}: ${all.trim().slice(0, 160)}`);
        else if (/panicked|�/.test(all)) bad.push(`${name}: ${all.slice(0, 160)}`);
        else if (want === "json") { try { JSON.parse(r.out); } catch (_) { bad.push(`${name}: not one JSON value: ${r.out.slice(0, 120)}`); } }
        else if (typeof want === "string" ? !all.includes(want) : !want.test(all)) bad.push(`${name}: ${String(want)} is missing: ${all.slice(0, 160)}`);
        if (args[0] === "key" && !args.includes("--show") && all.includes(app.key)) bad.push("key: printed without --show");
        if (r.ms > 3000 && args[0] !== "run") slow.push(`${name} ${(r.ms / 1000).toFixed(1)} s`);
      }
      need(!bad.length, bad.join(" || "));
      return `${C.length} commands${slow.length ? "; slow: " + slow.join(", ") : ""}`;
    });

    await step("text piped into the command line, with accents", async () => {
      const r = await D.cli(app, ["run", names[0], "--json", "--temperature", "0", "--max-tokens", "24"], { input: "Repita exatamente: ação, coração, 日本語, 🙂\n" });
      need(r.code === 0, `exit ${r.code} ${r.err.slice(0, 200)}`);
      const page = await D.ask(app, "page", user("Repita exatamente: ação, coração, 日本語, 🙂\n"), { maxTokens: 24 });
      need(JSON.parse(r.out).text === page.text, JSON.stringify([JSON.parse(r.out).text, page.text]));
      return JSON.stringify(page.text.slice(0, 60));
    });

    await step("a saved chat and the same answer after a kill and a restart", async () => {
      const c = await app.json("POST", "/api/chats", {});
      need(c.status === 200 && c.j && c.j.id, `a new chat: HTTP ${c.status} ${c.text.slice(0, 200)}`);
      const w = await app.json("PUT", "/api/chats/" + c.j.id, { title: "Day of use", messages: [{ role: "user", content: Q }, { role: "assistant", content: alone }] });
      need(w.status >= 200 && w.status < 300, `saving the chat: HTTP ${w.status} ${w.text.slice(0, 200)}`);
      const port = app.port;
      await app.kill9();
      app = await start();
      const l = await app.json("GET", "/api/chats/" + c.j.id);
      need(l.status === 200 && JSON.stringify(l.j).includes(JSON.stringify(alone).slice(1, 40)), `the chat after the restart: HTTP ${l.status} ${l.text.slice(0, 200)}`);
      need((await q()) === alone, "the answer changed after the restart");
      return `port ${port} then ${app.port}, chat and answer the same`;
    });

    await step("the memory does not grow with use", async () => {
      // the first round fills what is made once (the places for two requests, buffers); the rounds after it must stay level
      const mb = [], round = async (k) => { for (let i = 0; i < 4; i++) await Promise.all([0, 2].map((d) => D.ask(app, D.DOORS[d], user(`Question ${k}.${i}.${d}: name a colour and an animal.`), { maxTokens: 12 }))); mb.push(residentMb(app.pid)); };
      for (let k = 0; k < 5; k++) await round(k);
      if (mb.some((x) => x == null)) return "this system does not tell";
      const list = mb.map((x) => x.toFixed(0)).join(", ") + " MB after 8, 16, 24, 32 and 40 questions" + (mb0 ? ` (first answer of the day: ${mb0.toFixed(0)} MB)` : "");
      need(mb[4] - mb[1] < 25, list);
      return list;
    });
  } finally { if (app) { R.panic = /panicked at/.test(app.log()); await app.stop(); } }
  if (R.panic) { R.steps.push({ name: "no panic in the log", ok: false }); console.log("FAIL  the log of the program has a panic"); }
  R.failed = R.steps.filter((s) => !s.ok).length;
  if (o.out) fs.writeFileSync(o.out, JSON.stringify(R, null, 1));
  console.log(`\nday of use: ${R.steps.length - R.failed} passed, ${R.failed} failed`);
  return R;
}

function options(argv) {
  const a = (n, d) => { const i = argv.indexOf("--" + n); return i >= 0 && argv[i + 1] !== undefined ? argv[i + 1] : d; };
  return { exe: a("exe", ""), model: a("model", ""), second: a("second", ""), out: a("out", ""), only: a("only", "") ? new RegExp(a("only", ""), "i") : null, dir: a("dir", path.join(os.tmpdir(), "buriti-day-" + process.pid)) };
}

if (require.main === module) {
  const o = options(process.argv.slice(2));
  if (![o.exe, o.model, o.second].every((f) => f && fs.existsSync(f))) { console.error("usage: node tools/day-of-use.js --exe <buriti> --model <a.gguf> --second <b.gguf>"); process.exit(2); }
  main({ ...o, exe: path.resolve(o.exe), model: path.resolve(o.model), second: path.resolve(o.second) }).then((r) => process.exit(r.failed ? 1 : 0), (e) => { console.error("day-of-use: " + (e.stack || e)); process.exit(1); });
}
module.exports = { main, options, residentMb };
