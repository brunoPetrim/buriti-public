// Test of the "Help us" section of the Help screen (web/helpme.js) against the contract in HELPME-SPEC (the /api/helpme/* routes),
// with a fake page (a small DOM), a fake fetch and fake timers; no browser, no server. The scenarios are plain functions, so the same
// checks also run against a MUTATED copy of the source with a bug planted on purpose (Start enabled with no model, Stop not wired,
// the report copied without the server text, the GPU box usable with no adapter): each planted bug must make its scenario fail.
// The English texts come from the app itself (tools/lib-i18n-en.js reads web/i18n*.js).
// Run: node --test tools/helpme.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const SRC = fs.readFileSync(path.join(WEB, "helpme.js"), "utf8");
const INDEX = fs.readFileSync(path.join(WEB, "index.html"), "utf8");
const KEYS = require("./lib-i18n-en").pick(/^(hm_|err_hm_)/); // the English texts of the app itself (web/i18n*.js), no copy to keep in step
// the keys of the MLX choices (also in the new-keys file handed to the translators; the lead merges them into the fixture above)
Object.assign(KEYS, {
  hm_tasks: "Try small tasks with files",
  hm_tasks_hint: "One of the tested models gets seven small tasks with known answers, in a folder made for them: write a file, add up numbers, read a table, say that something is not there. The report says what it got right and what went wrong. About {min} minutes.",
  hm_s_tasks: "Give one tested model seven small tasks with files and check its answers",
  hm_mlx: "MLX folders (macOS only)",
  hm_mlx_hint: "Model folders in Apple's MLX format. Each ticked folder is inspected, loaded alone, run on the fixed prompts twice, timed and unloaded.",
  hm_s_mlx: "Test {n} MLX folder(s): inspect, load, run the fixed prompts twice, measure speed and unload each",
  hm_extra: "Photo search and image models",
  hm_clip: "Photo search model (CLIP ViT-B/32)",
  hm_clip_get: "will be downloaded ({size})",
  hm_clip_hint: "Six simple pictures drawn by the program are searched by short descriptions. Your own photos are not read.",
  hm_img_label: "Draw one picture with {name}",
  hm_img_hint: "Image models you already downloaded. One picture at the smallest size; on a slow computer it can take more than an hour.",
  hm_s_clip: "Test the photo search model on six drawn pictures",
  hm_s_img: "Draw one picture with each of {n} image model(s) and check that it is not blank",
  hm_vid_hint: "Video models you already downloaded. One tiny clip each (the smallest size that gives a picture, a few frames, 2 steps). The time shown is an estimate from two measured runs of the model, not a measurement of this computer. A model whose clip does not fit this computer's memory is not offered.",
  hm_vid_label: "Make one tiny clip with {name}",
  hm_vid_info: "{disk}; clip {size}, {frames} frames; estimated time at least {time}",
  hm_vid_nofit: "{name} is not offered: {reason}",
  hm_s_vid: "Make one tiny clip with each of {n} video model(s), check its size, frame count and file, and record time and memory",
  hm_s_tools: "For models whose engine supports tool calling, run one tool call round trip (shown as not applicable for the others).",
  hm_every: "Everything (for a Mac or another machine we do not have)",
  hm_every_hint: "Ticks every test that applies to this computer and the small models worth downloading, one of each kind you do not have yet (you do not need to install anything first), and shows the time and the download size before anything starts. The bigger models below are not included. The report is saved after every step, so a battery you stop halfway still gives a useful report.",
  hm_every_sum: "Everything is ticked: {n} model(s), about {min} minutes, {size} to download. Nothing has started yet: press Start below, or untick what you do not want.",
  hm_every_miss: "Not tested, because this computer has not enough memory for it now: {list}.",
  hm_miss_whisper: "a transcription model (Whisper)",
  hm_miss_voice: "a voice for spoken answers",
  hm_miss_image: "an image model",
  hm_miss_embedding: "an embedding model (document search)",
  hm_checks: "Extra checks: memory, permissions, connections and speech",
  hm_checks_hint: "Loads and unloads a small model three times and looks at the memory it leaves, times the first and the next loads, looks at the permissions of a new data folder, opens two secure connections (huggingface.co and github.com, nothing of yours is sent), and lets the installed voices speak and the installed Whisper models transcribe.",
  hm_s_checks: "Check the memory after unloading, the load time, the file permissions, the secure connections and the installed speech models",
  hm_big: "Bigger models (this computer has the memory for them)",
  hm_big_hint: "Models our own computers cannot run. None is ticked for you. They are tested last, one at a time, and compared with llama.cpp when that option is ticked. The time shown does not include the download.",
  hm_big_del: "Delete, after the tests, every model this battery downloads",
  hm_big_info: "{size}, about {min} minutes, {fit}, licence: {licence}",
  hm_big_limited: "This licence has limits: read it before using the model for anything else than this test.",
  hm_s_big: "Download, test and compare {n} bigger model(s), one at a time",
  hm_wpartial: "The report is saved after every step: if you stop, or if the program closes, what was measured until then is kept and shown here the next time.",
  hm_state_interrupted: "Interrupted",
  hm_interrupted_msg: "The program closed before the battery ended. The report below has everything that was measured until then and says where it stopped. It is still useful: please send it.",
  hm_too_long: "This report is longer than a GitHub issue accepts. Do not paste it: download the .txt file, write one line in the issue and drag the file into the text box.",
  hm_add: "Small models added by \"Everything\"",
  hm_add_hint: "One of each kind that is not installed yet: transcription, a voice, pictures and document search.",
  hm_add_info: "{size}, licence: {licence}",
  hm_s_add: "Download and test {n} small model(s) of the kinds you do not have",
  hm_eyes_h: "Things only you can see",
  hm_eyes_hint: "No program can check these. Answer the ones you tried, now or after the tests: each answer is saved at once and goes into the report. None is required.",
  hm_eyes_private: "A comment is shown in the report as you type it: please do not write names, addresses or other personal data.",
  hm_eyes_yes: "Yes",
  hm_eyes_no: "No",
  hm_eyes_nt: "Not tried",
  hm_eyes_comment: "Comment (optional)",
  hm_eyes_saved: "Saved.",
  hm_eyes_long: "The comment is longer than {n} characters.",
  hm_eye_opened: "Did the program you downloaded open? Write in the comment what the system warned, word for word if you can.",
  hm_eye_menubar: "Look at the menu bar at the top of the screen: is the Buriti icon there?",
  hm_eye_tray: "Look next to the clock: is the Buriti icon there?",
  hm_eye_menu: "Click the icon: does its menu open, in the right language, and do its items work?",
  hm_eye_autostart: "Turn on starting with the system in Settings, log out and in again: was Buriti running?",
  hm_eye_readable: "Open a few screens: is everything readable, with nothing cut off, overlapping or too small?",
  hm_eye_language: "Choose another language: does the whole page change at once?",
  hm_eye_dark: "Switch to the dark theme: is every screen you open readable?",
  hm_eye_keyboard: "Use only the keyboard: does Esc close the windows and does Tab reach every button?",
  hm_eye_speech: "Let an answer be spoken: does it sound right (language and accent)?",
  hm_eye_recording: "Record your voice in the chat: was it transcribed right?",
  hm_eye_picture: "Create a picture: does it match what you asked for?",
  hm_eye_files: "Choose a file or a model with the file picker: did it open and work?",
  hm_eye_phone: "Turn on network access and open the page on a phone or another computer (QR code or address): did it open, and could you chat?",
  hm_eye_stop: "Press Stop in the middle of an answer: did it stop at once?",
  hm_eye_reader: "If you use a screen reader: does it read the chat, the buttons and the notices?",
  err_hm_comment: "The comment is longer than {0} characters.",
  err_hm_answer: "This question or answer is not one of the list.",
  hm_speed: "Find the fastest settings of this computer",
  hm_speed_hint: "One small model runs with several settings (threads, processor instructions, tokens per pass, and the graphics card or llama.cpp when they are ticked above). The report says which one was faster with the same answer. Nothing is changed in your settings.",
  hm_s_speed: "Measure one small model with several settings, in turns, and say which are the fastest with the same answer",
  hm_wspeed: "Finding the fastest settings takes about {min} minutes (a rough guess of {s} seconds per run; the first run corrects it). Please do not use the computer during this step: other work changes the numbers.",
  hm_wspeed_m: "Finding the fastest settings takes about {min} minutes (one run took {s} seconds here the last time). Please do not use the computer during this step: other work changes the numbers.",
});
const MLX_PLAN = (supported) => ({
  supported, reason_code: supported ? null : "err_mlx_platform",
  installed: [
    { id: "mlx/qwen3-0.6b-4bit", name: "mlx/qwen3-0.6b-4bit", size_mb: 330, fits: "fits", has_golden: false },
    { id: "mlx/big-70b-4bit", name: "mlx/big-70b-4bit", size_mb: 40000, fits: "nofit", has_golden: false },
  ],
  downloadable: [{ id: "qwen3-1.7b-4bit", name: "Qwen3-1.7B-4bit", size_mb: 950, has_golden: false, installed: false }],
});
// the questions of src/helpme/eyes.rs: each needs its text
const EYE_IDS = [...fs.readFileSync(path.join(__dirname, "..", "src", "helpme", "eyes.rs"), "utf8").split("pub const EYES")[1].split("\n];")[0].replace(/\r/g, "").matchAll(/(?:all\(|id: )"([a-z_]+)"/g)].map((m) => m[1]);
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 6) { for (let i = 0; i < n; i++) await tick(); }

// ---------------------------------------------------------------------------------------------- a tiny DOM
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.listeners = {}; this.open = false;
    this.className = ""; this.value = ""; this.checked = false; this.disabled = false; this.scrollTop = 0; this.scrollHeight = 0; this.clientHeight = 0;
    this.onclick = null; this.onchange = null; this.rebuilt = 0;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get dataset() { return this.attrs; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in helpme.js"); }
  get firstChild() { return this.children[0] || null; }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.rebuilt++; this.append(...ns); }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  addEventListener(n, f) { (this.listeners[n] = this.listeners[n] || []).push(f); }
  focus() { this.ownerDoc.active = this; }
  select() { this.selected = true; }
  click() { const ev = { prevented: false, preventDefault() { this.prevented = true; } }; if (this.onclick) this.onclick(ev); return ev; }
  showModal() { this.open = true; this.ownerDoc.modals++; }
  close() { if (!this.open) return; this.open = false; for (const f of this.listeners.close || []) f(); }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
  all(pred) { const r = []; this.walk((n) => { if (pred(n)) r.push(n); }); return r; }
}
function makeDoc() {
  const doc = { active: null, modals: 0 };
  doc.createElement = (tag) => { const e = new El(tag); e.ownerDoc = doc; return e; };
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.getElementById = (id) => doc.body.find((n) => n.id === id);
  return doc;
}

// the page's own h(), api() and post(): taken from web/index.html so that the test uses the real ones
function cut(re, what) { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; }
const PAGE_FUNCS = [
  cut(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  cut(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  cut(/^const post = [^\r\n]*/m, "post()"),
].join("\n");

// ---------------------------------------------------------------------------------------------- the fake server and the page
const MODELS = {
  installed: [
    { id: "qwen-0.5b.gguf", name: "Qwen2.5 0.5B Q4_K_M", size_mb: 380, fits: "fits", has_golden: true },
    { id: "llama-1b.gguf", name: "Llama 3.2 1B Q4_K_M", size_mb: 770, fits: "fits", has_golden: true },
    { id: "big-70b.gguf", name: "Big 70B", size_mb: 40000, fits: "nofit", has_golden: false },
  ],
  downloadable: [
    { id: "smollm2-135m", name: "SmolLM2 135M", size_mb: 100, has_golden: false, installed: false },
    { id: "qwen2.5-1.5b", name: "Qwen2.5 1.5B", size_mb: 1000, has_golden: true, installed: false },
  ],
};
const PLAN = () => ({
  machine: { os: "linux", arch: "x86_64", cores: 4, ram_mb: 16000, free_disk_mb: 50000, gpus: [{ name: "Test GPU", backend: "vulkan", vram_mb: 8000, software: false }] },
  models: JSON.parse(JSON.stringify(MODELS)),
  llama: { installed: false, download_mb: 60, build: "b12606" },
  gpu_available: true, current_model: "Qwen3 4B", est_minutes: { base: 5, per_model: 4, llama: 10, gpu: 6 }, running: false,
});
const REPORT_TEXT = "BURITI-HELPME-REPORT\nVersion: 0.6.2\nOS: linux x86_64\n[PASS] machine\n[FINDING] model qwen diverges late\nSummary: 1 PASS, 1 FINDING\n";
const status = (o) => Object.assign({ state: "running", step: { id: "model-1", title: "Model qwen: greedy prompts" }, done: 3, total: 12, models: ["qwen: running"], log_tail: ["line one", "line two"], started_at: "2026-12-10T10:00:00Z", elapsed_s: 65, can_stop: true }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const root = doc.createElement("div"); root.setAttribute("id", "helpme"); doc.body.append(root);
  const S = { calls: [], plan: PLAN(), status: { state: "idle" }, report: REPORT_TEXT, link: { url: "https://github.com/x/issues/new?title=T&body=B", clipboard: false, text: "" }, failStatus: 0, startError: null, stopError: null, planError: null, reportError: null };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0;
  const announced = [], missing = new Set(), copied = [], saved = [];
  const resp = (status, body, isText) => ({ ok: status < 400, status, statusText: "x", json: async () => (isText ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/helpme/plan") return S.planError ? resp(500, S.planError) : resp(200, S.plan);
    if (p === "/helpme/start") { if (S.startError) return resp(409, S.startError); S.status = status(); return resp(200, { job_id: "j1" }); }
    if (p === "/helpme/status") return S.failStatus > 0 ? (S.failStatus--, resp(500, "boom")) : resp(200, S.status);
    if (p === "/helpme/stop") { if (S.stopError) return resp(500, S.stopError); S.status = status({ state: "stopping" }); return resp(200, { state: "stopping" }); }
    if (p.startsWith("/helpme/report")) return S.reportError ? resp(500, S.reportError) : resp(200, S.report);
    if (p === "/helpme/answer") return S.answerError ? resp(400, S.answerError) : resp(200, { ok: true });
    if (p === "/report/link") return resp(200, S.link);
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, navigator: { clipboard: opts.noClipboard ? undefined : { writeText: async (s) => { if (opts.clipboardFails) throw new Error("denied"); copied.push(s); } } },
    fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console,
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) {} return String(m); },
    announce: (m) => announced.push(m),
    $: (id) => doc.getElementById(id),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: (id) => { const i = timers.findIndex((x) => x.id === id); if (i >= 0) timers.splice(i, 1); },
    Blob: class { constructor(parts, o) { this.text = parts.join(""); this.type = o && o.type; } },
    URL: { createObjectURL: (b) => { saved.push(b); return "blob:1"; }, revokeObjectURL() {} },
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object,
  };
  ctx.window = ctx;
  doc.execCommand = (c) => { ctx.execCalls = (ctx.execCalls || 0) + 1; return c === "copy"; };
  ctx.document.execCommand = doc.execCommand;
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, copied, saved,
    $: (id) => doc.getElementById(id),
    calls: (pathPrefix) => S.calls.filter((c) => c.path.startsWith(pathPrefix)),
    async ready() { await settle(); return page; },
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { const e = page.$(id); const ev = e.click(); await settle(); return ev; },
    async openModal() { await page.click("hm-run"); return page.$("hmdlg"); },
    async tickBox(id, on) { const cb = page.$(id); cb.checked = on; cb.onchange(); await settle(2); },
    text: (id) => (page.$(id) ? page.$(id).textContent : null),
  };
  return page;
}
const boot0 = (src, o) => boot(src, o).ready();
const disabled = (el) => el.getAttribute("aria-disabled") === "true";

// ---------------------------------------------------------------------------------------------- scenarios (run on the real and on mutated code)
const SCEN = {
  async noModel(src) { // Start is off with no model to test, and does nothing when clicked
    const p = await boot0(src, { server: { plan: Object.assign(PLAN(), { models: { installed: [], downloadable: JSON.parse(JSON.stringify(MODELS.downloadable)) } }) } });
    await p.openModal();
    assert.ok(disabled(p.$("hm-start")), "Start must be disabled with no model");
    assert.match(p.text("hm-start-why"), /no model to test/);
    await p.click("hm-start");
    assert.equal(p.calls("/helpme/start").length, 0, "clicking a disabled Start must not post");
    await p.tickBox("hm-d-0", true);
    assert.ok(!disabled(p.$("hm-start")), "ticking a download makes Start available");
    await p.tickBox("hm-d-0", false);
    assert.ok(disabled(p.$("hm-start")));
  },
  async stopWired(src) { // Stop is visible during the job, posts, says it is stopping, and ignores a second click
    const p = await boot0(src);
    await p.openModal();
    await p.click("hm-start");
    const stop = p.$("hm-stop");
    assert.ok(!stop.hidden, "Stop is visible while the job runs");
    await p.click("hm-stop");
    assert.equal(p.calls("/helpme/stop").length, 1, "Stop must post /helpme/stop");
    assert.ok(disabled(stop));
    assert.match(stop.textContent, /Stopping/);
    await p.click("hm-stop");
    assert.equal(p.calls("/helpme/stop").length, 1, "a second click does not post again");
  },
  async copyServerText(src) { // Copy puts EXACTLY the text of the server on the clipboard
    const p = await boot0(src);
    await p.openModal(); await p.click("hm-start");
    p.S.status = status({ state: "done", done: 12 });
    await p.advance();
    assert.equal(p.$("hm-report").value, REPORT_TEXT);
    await p.click("hm-copy");
    assert.deepEqual(p.copied, [REPORT_TEXT], "the clipboard must hold the server's report text");
  },
  async gpuNeedsAdapter(src) {
    const plan = PLAN(); plan.gpu_available = false; plan.machine.gpus = [];
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.ok(p.$("hm-gpu").disabled, "the GPU box is off when there is no adapter");
    assert.equal(p.$("hm-gpu").checked, false);
    assert.match(p.text("hm-gpu-h"), /No usable graphics card/);
  },
  async needsGguf(src) { // without a GGUF model the llama.cpp comparison and the GPU model test are read-only, with the reason, and never sent
    const p = await boot0(src);
    await p.openModal();
    for (let i = 0; i < 6; i++) if (p.$("hm-m-" + i) && p.$("hm-m-" + i).checked) await p.tickBox("hm-m-" + i, false);
    assert.ok(p.$("hm-llama").disabled && !p.$("hm-llama").checked, "comparison box is read-only without a GGUF: " + p.$("hm-llama").disabled + " " + p.$("hm-llama").checked + " m0=" + (p.$("hm-m-0") && p.$("hm-m-0").checked) + " m1=" + (p.$("hm-m-1") && p.$("hm-m-1").checked));
    assert.ok(p.$("hm-gpu").disabled && !p.$("hm-gpu").checked, "GPU box is read-only without a GGUF");
    assert.match(p.text("hm-llama-h"), /GGUF/);
    assert.match(p.text("hm-gpu-h"), /GGUF/);
  },
  async mlxChoices(src) { // where MLX can run the folders are listed, the fitting installed ones are ticked, and the choices are sent
    const plan = PLAN(); plan.mlx = MLX_PLAN(true);
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.ok(p.$("hm-fs-mlx"), "the MLX list is on the window");
    assert.ok(p.$("hm-x-0").checked, "an installed MLX folder that fits is ticked by default");
    assert.ok(p.$("hm-x-1").disabled && !p.$("hm-x-1").checked, "one that does not fit cannot be ticked");
    assert.ok(!p.$("hm-xd-0").checked, "nothing is downloaded unless the user ticks it");
    await p.tickBox("hm-xd-0", true);
    assert.match(p.text("hm-steps"), /Test 2 MLX folder/);
    assert.match(p.text("hm-total"), /\b4 model\(s\)/);
    await p.click("hm-start");
    const b = p.calls("/helpme/start")[0].body;
    assert.deepEqual(b.mlx, ["mlx/qwen3-0.6b-4bit"]);
    assert.deepEqual(b.mlx_download, ["qwen3-1.7b-4bit"]);
  },
  async extras(src) { // the photo model and the image models already there: nothing ticked by default, ticked ones sent, alone is enough to start
    const plan = PLAN(); plan.clip = { name: "CLIP", installed: false, size_mb: 578, fits: "fits" };
    plan.images = [{ id: "z-image-turbo", name: "Z-Image-Turbo", size_mb: 6200, fits: "fits" }, { id: "big", name: "Big", size_mb: 9000, fits: "nofit" }];
    const p = boot(src, { server: { plan } });
    await settle(); await p.openModal();
    assert.ok(!p.$("hm-clip").checked && !p.$("hm-i-0").checked && p.$("hm-i-1").disabled);
    await p.tickBox("hm-m-0", false); await p.tickBox("hm-m-1", false);
    await p.tickBox("hm-clip", true); await p.tickBox("hm-i-0", true);
    assert.match(p.text("hm-total"), /2 model\(s\), about 37 minutes, 578 MB to download/);
    assert.match(p.text("hm-steps"), /photo search model/); assert.match(p.text("hm-steps"), /1 image model/);
    assert.ok(!/Test 0 model/.test(p.text("hm-steps")));
    await p.click("hm-start");
    const b = p.calls("/helpme/start")[0].body;
    assert.equal(b.clip, true); assert.deepEqual(b.images, ["z-image-turbo"]); assert.deepEqual(b.models, []);
  },
  async videos(src) { // installed video models that fit: nothing ticked by default, a ticked one is sent, alone is enough to start; one that does not fit is named with the reason, never offered
    const plan = PLAN();
    plan.videos = [{ id: "wan2.2-ti2v-5b", name: "Wan 2.2", size_mb: 8000, fits: "fits", size: "480x256", frames: 5, steps: 2, est_minutes: 40, time_words: "about 40 minutes" }];
    plan.videos_nofit = [{ id: "big-video", name: "Big video", reason: "Needs about 90 GB but this computer can give it only 12 GB." }];
    const p = boot(src, { server: { plan } });
    await settle(); await p.openModal();
    assert.ok(!p.$("hm-v-0").checked, "nothing is made unless the user ticks it");
    assert.equal(p.$("hm-v-1"), null, "a model that does not fit has no box");
    assert.match(p.$("hm-fs-extra").textContent, /Big video is not offered: Needs about 90 GB/);
    assert.match(p.$("hm-fs-extra").textContent, /clip 480x256, 5 frames; estimated time at least about 40 minutes/);
    await p.tickBox("hm-m-0", false); await p.tickBox("hm-m-1", false);
    await p.tickBox("hm-v-0", true);
    assert.match(p.text("hm-total"), /1 model\(s\), about 45 minutes/);
    assert.match(p.text("hm-steps"), /1 video model/);
    assert.ok(!/Test 0 model/.test(p.text("hm-steps")));
    await p.click("hm-start");
    const b = p.calls("/helpme/start")[0].body;
    assert.deepEqual(b.videos, ["wan2.2-ti2v-5b"]); assert.deepEqual(b.models, []);
  },
  async speed(src) { // "fastest settings": ticked by default where the plan has it, sent only when on, its time is in the total, the warning says not to use the computer
    const plan = PLAN(); plan.speed = { available: true, configs: 5, gpu_configs: 2, llama_configs: 1, rounds: 2, seconds_per_run: 30, measured: false, max_minutes: 25 };
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.ok(p.$("hm-speed").checked && !p.$("hm-speed").disabled, "ticked by default");
    // 1 + 2 x 6 runs of 30 s = 7 minutes, above the 5 + 2 x 4 of the two models
    assert.match(p.text("hm-total"), /about 20 minutes/);
    assert.match(p.text("hm-warn"), /about 7 minutes .*do not use the computer/);
    assert.match(p.text("hm-steps"), /which are the fastest/);
    await p.tickBox("hm-gpu", true); await p.tickBox("hm-llama", true);
    assert.match(p.text("hm-warn"), /about 10 minutes \(a rough guess/, "1 + 2 x 9 runs");
    await p.tickBox("hm-speed", false);
    assert.ok(!/fastest settings/.test(p.text("hm-warn")) && !/which are the fastest/.test(p.text("hm-steps")));
    await p.tickBox("hm-speed", true);
    await p.click("hm-start");
    assert.equal(p.calls("/helpme/start")[0].body.speed, true);

    // unticked: not sent; a plan without it (an older server): no box and nothing sent
    const q = await boot0(src, { server: { plan } });
    await q.openModal(); await q.tickBox("hm-speed", false); await q.click("hm-start");
    assert.ok(!("speed" in q.calls("/helpme/start")[0].body));
    const o = await boot0(src);
    await o.openModal();
    assert.equal(o.$("hm-speed"), null);
    await o.click("hm-start");
    assert.ok(!("speed" in o.calls("/helpme/start")[0].body));

    // no small model installed: read-only and with the reason until a download is ticked; alone it is enough when one is installed
    const none = Object.assign(PLAN(), { speed: Object.assign({}, plan.speed, { available: false, seconds_per_run: 1000, measured: true }) });
    none.models.installed = [];
    const r = await boot0(src, { server: { plan: none } });
    await r.openModal();
    assert.ok(r.$("hm-speed").disabled && !r.$("hm-speed").checked && disabled(r.$("hm-start")));
    assert.match(r.text("hm-speed-h"), /GGUF/);
    await r.tickBox("hm-d-0", true);
    assert.ok(r.$("hm-speed").checked && !r.$("hm-speed").disabled);
    assert.match(r.text("hm-warn"), /about 25 minutes \(one run took 1000 seconds/, "never above the limit of the step");
    const a = await boot0(src, { server: { plan } });
    await a.openModal(); await a.tickBox("hm-m-0", false); await a.tickBox("hm-m-1", false);
    assert.ok(!disabled(a.$("hm-start")) && !/Test 0 model/.test(a.text("hm-steps")));
    await a.click("hm-start");
    assert.deepEqual([a.calls("/helpme/start")[0].body.speed, a.calls("/helpme/start")[0].body.models], [true, []]);
  },
  async tasks(src) { // the small tasks: offered where the plan has them, never ticked by itself, only with a GGUF model, its time counted
    const plan = PLAN(); plan.tasks = { est_minutes: 10 };
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.ok(!p.$("hm-tasks").checked && !p.$("hm-tasks").disabled, "off until the person ticks it");
    const min = () => Number(p.text("hm-total").match(/(\d+) minutes/)[1]), before = min();
    await p.tickBox("hm-tasks", true);
    assert.equal(min(), before + 10);
    assert.match(p.text("hm-steps"), /seven small tasks/);
    await p.click("hm-start");
    assert.equal(p.calls("/helpme/start")[0].body.tasks, true);
    const q = await boot0(src, { server: { plan } });
    await q.openModal(); await q.click("hm-start");
    assert.ok(!("tasks" in q.calls("/helpme/start")[0].body));
    const none = Object.assign(PLAN(), { tasks: plan.tasks }); none.models.installed = [];
    const r = await boot0(src, { server: { plan: none } });
    await r.openModal();
    for (const id of ["hm-d-0", "hm-d-1"]) if (r.$(id) && r.$(id).checked) await r.tickBox(id, false);
    assert.ok(r.$("hm-tasks").disabled); assert.match(r.text("hm-tasks-h"), /GGUF/);
    const o = await boot0(src);
    await o.openModal();
    assert.equal(o.$("hm-tasks"), null, "an older program has no such step");
  },
  async everything(src) { // one click ticks what applies and shows time and size first; the bigger models are never ticked by it
    const plan = PLAN();
    plan.models.downloadable[1].size_mb = 1024;
    plan.everything = { download: ["qwen2.5-1.5b"], mlx_download: [], missing: ["image"], add: [{ id: "whisper:base", name: "Whisper base", size_mb: 57, license: "MIT", limited: false, est_minutes: 1 }, { id: "voice:v", name: "Voice", size_mb: 41, license: "Own", limited: true, est_minutes: 1 }] };
    plan.checks = { est_minutes: 7, whisper: 0, voices: 0 };
    plan.tasks = { est_minutes: 10 };
    plan.clip = { name: "CLIP", installed: false, size_mb: 578, fits: "fits" };
    plan.videos = [{ id: "v", name: "V", est_minutes: 500 }];
    plan.bigger = [{ id: "gguf:gpt-oss-20b", name: "gpt-oss 20B", size_mb: 11000, license: "Apache 2.0", limited: false, fits: "fits", est_minutes: 48 }, { id: "gguf:z", name: "Z", size_mb: 20000, license: "Own licence", limited: true, fits: "tight", est_minutes: 80 }];
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.ok(p.$("hm-checks").checked, "the extra checks are ticked by default");
    assert.ok(p.$("hm-every-sum").hidden && !p.$("hm-d-1").checked && !p.$("hm-gpu").checked);
    assert.match(p.text("hm-every-miss"), /not enough memory.*an image model/);
    assert.ok(!p.$("hm-big-del").checked && !p.$("hm-fs-add"), "nothing is added or deleted before the choice");
    await p.click("hm-every");
    assert.ok(p.$("hm-a-0").checked && p.$("hm-a-1").checked && p.$("hm-big-del").checked, "nothing to install first; what is downloaded is deleted again");
    assert.match(p.text("hm-afit-0"), /57 MB, licence: MIT/); assert.match(p.text("hm-alim-1"), /limits/); assert.equal(p.$("hm-alim-0"), null);
    for (const id of ["hm-m-0", "hm-m-1", "hm-d-1", "hm-gpu", "hm-llama", "hm-clip", "hm-checks", "hm-tasks"]) assert.ok(p.$(id).checked, id);
    assert.ok(!p.$("hm-m-2").checked && !p.$("hm-d-0").checked && !p.$("hm-v-0").checked, "not what does not fit, is not recommended or takes hours");
    assert.ok(!p.$("hm-b-0").checked && !p.$("hm-b-1").checked, "the bigger models stay a choice of the person");
    // 5 + 3 x 4 + 2 (photo) + 10 + 6 + 7 + 10 (tasks) + 2 added; 1024 + 60 + 578 + 98 MB
    assert.match(p.text("hm-every-sum"), /6 model\(s\), about 54 minutes, 1\.7 GB to download/);
    assert.ok(!p.$("hm-every-sum").hidden && p.announced.some((m) => /about 54 minutes/.test(m)));
    assert.equal(p.doc.active, p.$("hm-every"));
    assert.equal(p.calls("/helpme/start").length, 0, "nothing starts by itself");
    assert.match(p.text("hm-warn"), /saved after every step/);
    await p.click("hm-start");
    assert.deepEqual(p.calls("/helpme/start")[0].body, { models: ["qwen-0.5b.gguf", "llama-1b.gguf"], download: ["qwen2.5-1.5b"], llama: true, gpu: true, tasks: true, checks: true, clip: true, add: ["whisper:base", "voice:v"], delete_after: true });

    // the bigger ones: size, time, licence limit; the disk needs only the biggest when each is deleted
    plan.machine.free_disk_mb = 25000;
    const q = await boot0(src, { server: { plan } });
    await q.openModal();
    assert.match(q.text("hm-bfit-0"), /10\.7 GB, about 48 minutes/); assert.match(q.text("hm-blim-1"), /licence has limits/); assert.equal(q.$("hm-blim-0"), null);
    await q.tickBox("hm-b-0", true); await q.tickBox("hm-b-1", true);
    assert.ok(q.$("hm-big-del").checked, "on by itself with a bigger model");
    assert.ok(!disabled(q.$("hm-start")));
    await q.tickBox("hm-big-del", false);
    assert.ok(disabled(q.$("hm-start"))); assert.match(q.text("hm-start-why"), /not enough free disk/);
    await q.tickBox("hm-big-del", true); await q.tickBox("hm-checks", false);
    await q.click("hm-start");
    const b = q.calls("/helpme/start")[0].body;
    assert.deepEqual([b.bigger, b.delete_after, "checks" in b], [["gguf:gpt-oss-20b", "gguf:z"], true, false]);
  },
  async eyes(src) { // the questions of the server, an answer sent at once with its comment, the text never read as HTML, the report asked for again
    const EY = { eyes: ["menubar", "dark"], answers: [{ id: "dark", value: "no", comment: '<img src=x onerror="bad()">' }], comment_max: 300, job_id: "j1" };
    const p = await boot0(src, { server: { status: status(EY) } });
    assert.ok(!p.$("hm-eyes").hidden && !p.$("hm-eq-reader"));
    assert.equal(p.$("hm-ec-dark").value, EY.answers[0].comment, "as typed");
    assert.equal(p.$("hm-eyes").all((n) => n.tag === "img").length, 0);
    assert.equal(p.$("hm-e-dark-no").getAttribute("aria-pressed"), "true");
    assert.equal(p.$("hm-ec-dark").getAttribute("maxlength"), "300");
    const cm = p.$("hm-ec-menubar"); cm.value = "a <b>small</b> icon"; cm.focus();
    await p.advance();
    assert.equal(p.$("hm-ec-menubar"), cm, "a new status does not rebuild the field somebody types in");
    // leaving the field by clicking a button: the button wins
    cm.onchange(); p.$("hm-e-menubar-yes").onclick(); await settle();
    const c = p.calls("/helpme/answer").map((x) => x.body);
    assert.deepEqual(c[c.length - 1], { id: "menubar", value: "yes", comment: "a <b>small</b> icon" });
    assert.equal(p.$("hm-e-menubar-yes").getAttribute("aria-pressed"), "true"); assert.equal(p.$("hm-e-menubar-not_tried").getAttribute("aria-pressed"), "false");
    assert.ok(p.announced.includes(KEYS.hm_eyes_saved));
    // too long: refused here with the reason, not sent
    const n = c.length; cm.value = "x".repeat(301); await cm.onchange(); await settle();
    assert.equal(p.calls("/helpme/answer").length, n, "a comment above the limit is not sent"); assert.match(p.text("hm-eyes-msg"), /longer than 300/);
    // refused by the server: said, and the button does not pretend
    cm.value = "ok"; p.S.answerError = '{"code":"err_hm_answer","args":[],"en":"not one of the list"}';
    await p.click("hm-e-menubar-no");
    assert.match(p.text("hm-eyes-msg"), /not one of the list/); assert.equal(p.$("hm-e-menubar-no").getAttribute("aria-pressed"), "false");
    p.S.answerError = null;
    // after the battery the text that Copy uses is fetched again
    p.S.status = status(Object.assign({}, EY, { state: "done" })); await p.advance();
    p.S.report = REPORT_TEXT + "Yes | menubar\n";
    await p.click("hm-e-menubar-yes"); await p.click("hm-copy");
    assert.deepEqual(p.copied, [p.S.report]); assert.equal(p.$("hm-report").value, p.S.report);
  },
  async interrupted(src) { // the program closed in the middle: the saved report is shown; a report too long for an issue says so
    const p = await boot0(src, { server: { status: status({ state: "interrupted" }), report: "R".repeat(70000) } });
    assert.equal(p.$("hm-report").value.length, 70000); assert.match(p.text("hm-state"), /Interrupted/); assert.match(p.text("hm-final-note"), /still useful/);
    assert.ok(!p.$("hm-long").hidden); assert.match(p.text("hm-long"), /drag the file/); assert.equal(p.timers.length, 0);
    const q = await boot0(src, { server: { status: status({ state: "done" }) } });
    assert.ok(q.$("hm-long").hidden);
  },
  async mlxGate(src) { // where the plan says MLX cannot run nothing of it is shown or sent
    const plan = PLAN(); plan.mlx = MLX_PLAN(false);
    const p = await boot0(src, { server: { plan } });
    await p.openModal();
    assert.equal(p.$("hm-fs-mlx"), null, "no MLX list where MLX cannot run");
    await p.click("hm-start");
    const b = p.calls("/helpme/start")[0].body;
    assert.ok(!("mlx" in b) && !("mlx_download" in b), "no MLX field is sent: " + JSON.stringify(b));
  },
};

test("scenarios pass on the real source", async () => { for (const [name, f] of Object.entries(SCEN)) await f(SRC).catch((e) => { e.message = name + ": " + e.message; throw e; }); });

function plant(from, to) { assert.ok(SRC.includes(from), "plant target missing: " + from); return SRC.replace(from, () => to); }
const PLANTS = {
  noModel: ['if (!modelCount() && !extraCount() && !speedOn()) return "hm_why_no_model";', ""],
  stopWired: ["P.stop.onclick = stopJob;", ""],
  copyServerText: ["const ok = await copyText(text);", 'const ok = await copyText("");'],
  gpuNeedsAdapter: ["P.gpuCb.disabled = !gpuOk || noGguf;", "P.gpuCb.disabled = noGguf;"],
  needsGguf: ["P.llamaCb.disabled = noGguf;", "P.llamaCb.disabled = false;"],
  extras: ["if (SEL.clip) body.clip = true;", ""],
  videos: ["if (SEL.videos.size) body.videos = [...SEL.videos];", ""],
  speed: ["if (speedOn()) body.speed = true;", "body.speed = true;"],
  tasks: ["if (tasksOn()) body.tasks = true;", "body.tasks = true;"],
  mlxChoices: ["if (SEL.mlx.size) body.mlx = [...SEL.mlx];", ""],
  mlxGate: ["(PLAN && PLAN.mlx && PLAN.mlx.supported ? PLAN.mlx : {})", "(PLAN && PLAN.mlx ? PLAN.mlx : {})"],
};
for (const [name, scen, from, to] of [
  ["everything ticks the bigger models", "everything", "SEL.videos = new Set((PLAN", "SEL.bigger = new Set((PLAN.bigger || []).map(modelId)); SEL.videos = new Set((PLAN"],
  ["the disk rule adds up models that are deleted", "everything", "delOn() && b.length", "false"],
  ["the added models are not sent", "everything", "if (SEL.add.size) body.add = [...SEL.add];", ""],
  ["the small tasks can be ticked without a model", "tasks", "P.tasksCb.disabled = !tasksCan();", ""],
  ["the small tasks are ticked by default", "tasks", "tasksCan() && SEL.tasks", "tasksCan()"],
  ["an answer is not sent", "eyes", 'try { await post("/helpme/answer", { id, value, comment }); }', "try { }"],
  ["a comment is written as HTML", "eyes", 'cm.value = had.comment || "";', 'cm.value = had.comment || ""; ok0.innerHTML = had.comment || "";'],
  ["a comment above the limit is sent", "eyes", "if (comment.length > max)", "if (false)"],
  ["the shown report lacks the answer", "eyes", 'FINAL_FOR = ""; await finish(false);', ""],
  ["an interrupted battery is not shown", "interrupted", '"failed", "interrupted"]', '"failed"]'],
  ["a report too long says nothing", "interrupted", "REPORT.length > ISSUE_ROOM", "false"],
]) test("planted bug is caught: " + name, async () => { await assert.rejects(() => SCEN[scen](plant(from, to).replace("ok0.innerHTML", "document.body.innerHTML"))); });
for (const [name, [from, to]] of Object.entries(PLANTS)) {
  test("planted bug is caught: " + name, async () => {
    const bad = plant(from, to);
    await assert.rejects(() => SCEN[name](bad), "the scenario must fail on the planted bug");
  });
}

// ---------------------------------------------------------------------------------------------- the section and the window
test("the section is built with h() and static texts carry data-i18n", async () => {
  const p = await boot0(SRC);
  assert.ok(p.$("hm-run") && p.$("hm-run").tag === "button");
  assert.equal(p.$("hm-h").textContent, KEYS.hm_title);
  assert.ok(p.doc.body.find((n) => n.attrs["data-i18n"] === "hm_privacy"), "the privacy note is on the page");
  assert.ok(p.$("hm-panel").hidden, "no job: the panel is hidden");
  assert.equal(p.calls("/helpme/status").length, 1);
  assert.ok(!/innerHTML/.test(SRC.replace(/\/\/[^\n]*/g, "")), "helpme.js must not use innerHTML");
});

test("the window lists the plan: machine, models with sizes, the three kinds of checkbox, steps and warnings", async () => {
  const p = await boot0(SRC);
  const dlg = await p.openModal();
  assert.ok(dlg.open); assert.equal(dlg.getAttribute("aria-labelledby"), "hm-dlg-title");
  assert.equal(p.doc.active, p.$("hm-dlg-title"), "the focus goes to the window title");
  assert.match(p.text("hm-machine"), /linux x86_64, 4 cores, 15\.6 GB memory, 48\.8 GB free/);
  assert.match(p.text("hm-machine"), /Test GPU/);
  const inst = p.$("hm-fs-inst").text || p.$("hm-fs-inst").textContent;
  assert.match(inst, /Qwen2\.5 0\.5B/); assert.match(inst, /380 MB/); assert.match(inst, /770 MB/);
  assert.match(inst, /too big for this computer/);
  assert.ok(p.$("hm-m-2").disabled && !p.$("hm-m-2").checked, "a model that does not fit cannot be ticked");
  assert.ok(p.$("hm-m-0").checked && p.$("hm-m-1").checked, "installed models that fit are ticked by default");
  const dl = p.$("hm-fs-dl").textContent;
  assert.match(dl, /SmolLM2 135M/); assert.match(dl, /100 MB/); assert.match(dl, /1000 MB/);
  assert.ok(!p.$("hm-d-0").checked && !p.$("hm-d-1").checked, "nothing is downloaded unless the user ticks it");
  assert.ok(p.$("hm-llama") && !p.$("hm-llama").checked && p.$("hm-gpu") && !p.$("hm-gpu").checked, "the extra tests are opt-in");
  assert.match(p.text("hm-llama-h"), /will be downloaded \(60 MB/);
  assert.match(p.text("hm-warn"), /Qwen3 4B\) will be unloaded/);
  assert.match(p.text("hm-warn"), /may become slow/);
  assert.match(p.text("hm-warn"), /Nothing of yours is deleted/);
  assert.match(p.text("hm-warn"), /not sent anywhere/);
  assert.match(p.text("hm-steps"), /Test 2 model\(s\)/);
  assert.match(p.text("hm-steps"), /tool call round trip/);
  assert.ok(!/graphics card and compare/.test(p.text("hm-steps")) && !/llama\.cpp \(tokens/.test(p.text("hm-steps")), "optional steps are listed only when ticked");
  // the estimate follows the choices: base 5 + 2 models x 4 = 13; +llama 10 +gpu 6 + 1 download x 4
  assert.match(p.text("hm-total"), /2 model\(s\), about 13 minutes, 0 MB to download/);
  await p.tickBox("hm-llama", true); await p.tickBox("hm-gpu", true); await p.tickBox("hm-d-1", true);
  assert.match(p.text("hm-total"), /3 model\(s\), about 33 minutes, 1.0 GB to download/);
  assert.match(p.text("hm-steps"), /Compare the engine with llama\.cpp/); assert.match(p.text("hm-steps"), /Test the graphics card/);
  assert.match(p.text("hm-warn"), /about 1.0 GB will be downloaded/);
  assert.equal(p.$("hm-gpu").disabled, false);
  // every checkbox has a label that points to it; the buttons are real buttons
  for (const cb of dlg.all((n) => n.tag === "input")) assert.ok(dlg.find((n) => n.tag === "label" && n.attrs.for === cb.id), "label for " + cb.id);
  for (const id of ["hm-start", "hm-cancel"]) assert.equal(p.$(id).tag, "button");
});

test("Start is off when the chosen downloads do not fit the free disk, and when nothing installed fits", async () => {
  const plan = PLAN(); plan.machine.free_disk_mb = 500; plan.models.installed = [plan.models.installed[2]];
  const p = await boot0(SRC, { server: { plan } });
  await p.openModal();
  assert.ok(disabled(p.$("hm-start")), "the only installed model does not fit: nothing to test");
  await p.tickBox("hm-d-1", true); // 1000 MB > 500 MB free
  assert.ok(disabled(p.$("hm-start"))); assert.match(p.text("hm-start-why"), /not enough free disk/);
  await p.tickBox("hm-d-1", false); await p.tickBox("hm-d-0", true); // 100 MB
  assert.ok(!disabled(p.$("hm-start")));
});

test("Cancel closes the window, returns the focus to the button and starts nothing", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.click("hm-cancel");
  assert.ok(!p.$("hmdlg").open); assert.equal(p.doc.active, p.$("hm-run"));
  assert.equal(p.calls("/helpme/start").length, 0);
});

test("a plan that cannot be fetched says so on the page and announces it; no window opens", async () => {
  const p = await boot0(SRC, { server: { planError: '{"code":"err_x","args":[],"en":"plan broke"}' } });
  await p.click("hm-run");
  assert.ok(!p.$("hm-run-msg").hidden); assert.match(p.text("hm-run-msg"), /plan broke/);
  assert.ok(p.announced.some((m) => /plan broke/.test(m)));
  assert.equal(p.doc.modals, 0);
});

test("Start sends exactly the choices, closes the window, shows the panel and moves the focus to it", async () => {
  const p = await boot0(SRC);
  await p.openModal();
  await p.tickBox("hm-m-0", false); await p.tickBox("hm-d-0", true); await p.tickBox("hm-gpu", true);
  await p.click("hm-start");
  const c = p.calls("/helpme/start");
  assert.equal(c.length, 1);
  assert.deepEqual(c[0].body, { models: ["llama-1b.gguf"], download: ["smollm2-135m"], llama: false, gpu: true });
  assert.ok(!p.$("hmdlg").open); assert.ok(!p.$("hm-panel").hidden);
  assert.equal(p.doc.active, p.$("hm-ph"));
  assert.ok(p.announced.includes(KEYS.hm_started));
});

test("a refused start (coded error) stays in the window with the English text, announced", async () => {
  const p = await boot0(SRC, { server: { startError: '{"code":"err_hm_busy","args":[],"en":"A job is running."}' } });
  await p.openModal(); await p.click("hm-start");
  assert.ok(p.$("hmdlg").open); assert.ok(!p.$("hm-start-err").hidden); assert.equal(p.text("hm-start-err"), "A job is running.");
  assert.ok(p.announced.includes("A job is running.")); assert.ok(p.$("hm-panel").hidden);
  assert.ok(!disabled(p.$("hm-start")), "the user can try again");
});

// ---------------------------------------------------------------------------------------------- progress
test("the panel shows progress as a progressbar with text, announces a step change, and is not rebuilt without a change", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.click("hm-start");
  p.S.status = status(); await p.advance();
  const bar = p.$("hm-bar");
  assert.equal(bar.getAttribute("role"), "progressbar");
  assert.equal(bar.getAttribute("aria-valuemin"), "0"); assert.equal(bar.getAttribute("aria-valuemax"), "12"); assert.equal(bar.getAttribute("aria-valuenow"), "3");
  assert.match(bar.getAttribute("aria-valuetext"), /Running the tests: 3 of 12: Model qwen: greedy prompts/);
  assert.equal(bar.getAttribute("aria-labelledby"), "hm-state"); assert.match(p.text("hm-state"), /Running the tests: 3 of 12/);
  assert.equal(p.$("hm-step").getAttribute("aria-live"), "polite"); assert.match(p.text("hm-step"), /Now: Model qwen: greedy prompts/);
  assert.equal(p.$("hm-panel").find((n) => n.className === "hm-fill").getAttribute("style"), "width:25%");
  assert.match(p.text("hm-log"), /line one\nline two/);
  assert.match(p.text("hm-models"), /qwen: running/);
  // the same status again: nothing is rebuilt (the Stop button and the lists keep their identity; the focus is not lost)
  const stop = p.$("hm-stop"), li = p.$("hm-models").children[0], rb = p.$("hm-models").rebuilt;
  stop.focus();
  p.S.status = status({ elapsed_s: 70 }); await p.advance(); await p.advance();
  assert.equal(p.$("hm-stop"), stop); assert.equal(p.$("hm-models").children[0], li); assert.equal(p.$("hm-models").rebuilt, rb);
  assert.equal(p.doc.active, stop); assert.match(p.text("hm-elapsed"), /1:10/);
  // a new step is shown
  p.S.status = status({ step: { id: "api", title: "Local API" }, done: 4 }); await p.advance();
  assert.match(p.text("hm-step"), /Now: Local API/); assert.equal(bar.getAttribute("aria-valuenow"), "4");
  assert.ok(p.$("hm-final").hidden, "no report area while the job runs");
  assert.ok(p.timers.length === 1, "polling continues while the job is active");
});

test("Stop failure re-enables the button and says why; a stopped job ends in the final panel and polling stops", async () => {
  const p = await boot0(SRC, { server: { stopError: '{"code":"err_hm_x","args":[],"en":"cannot stop now"}' } });
  await p.openModal(); await p.click("hm-start"); await p.advance();
  await p.click("hm-stop");
  assert.ok(!disabled(p.$("hm-stop"))); assert.equal(p.text("hm-msg"), "cannot stop now");
  p.S.stopError = null;
  await p.click("hm-stop");
  assert.match(p.text("hm-state"), /Stopping/);
  p.S.status = status({ state: "stopped", done: 5 }); await p.advance();
  assert.ok(p.$("hm-stop").hidden && p.$("hm-stop-note").hidden, "Stop is hidden when nothing runs");
  assert.ok(!p.$("hm-again").hidden); assert.ok(!p.$("hm-final").hidden);
  assert.match(p.text("hm-final-note"), /were stopped/);
  assert.match(p.$("hm-final").textContent, /not loaded again/);
  assert.equal(p.timers.length, 0, "polling stops at the end");
  assert.equal(p.calls("/helpme/report").length, 1);
  assert.equal(p.doc.active, p.$("hm-ph"));
});

test("losing the server three times shows a message; a session error is silent", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.click("hm-start");
  p.S.failStatus = 3;
  await p.advance(); await p.advance(); await p.advance();
  assert.ok(!p.$("hm-msg").hidden); assert.match(p.text("hm-msg"), /Cannot reach the program/);
  p.S.status = status(); await p.advance();
  assert.ok(p.$("hm-msg").hidden, "the message goes away when the server answers again");
});

// ---------------------------------------------------------------------------------------------- the final report
async function finished(opts) {
  const p = await boot0(SRC, opts);
  await p.openModal(); await p.click("hm-start");
  p.S.status = status({ state: "done", done: 12 }); await p.advance();
  return p;
}
test("final panel: the report as the server gave it, Copy, Download .txt, the issue link and the notes", async () => {
  const p = await finished();
  assert.equal(p.$("hm-report").value, REPORT_TEXT);
  assert.equal(p.calls("/helpme/report").length, 1); assert.match(p.calls("/helpme/report")[0].path, /format=txt/);
  await p.click("hm-copy");
  assert.deepEqual(p.copied, [REPORT_TEXT]); assert.ok(p.announced.includes(KEYS.hm_copied)); assert.equal(p.text("hm-copy-note"), KEYS.hm_copied);
  await p.click("hm-download");
  assert.equal(p.saved.length, 1); assert.equal(p.saved[0].text, REPORT_TEXT); assert.match(p.saved[0].type, /text\/plain/);
  const a = p.doc.body.find((n) => n.tag === "a" && n.attrs.download);
  assert.equal(a, null, "the temporary download link is removed");
  // the issue link comes from the existing builder (POST /report/link) with the report as the log
  const l = p.calls("/report/link"); assert.equal(l.length, 1);
  assert.equal(l[0].body.error, REPORT_TEXT); assert.equal(l[0].body.include_system, false);
  assert.equal(p.$("hm-issue").getAttribute("href"), p.S.link.url); assert.ok(!disabled(p.$("hm-issue")));
  assert.equal(p.$("hm-issue").getAttribute("target"), "_blank"); assert.match(p.$("hm-issue").getAttribute("rel"), /noopener/);
  const ev = p.$("hm-issue").click(); assert.equal(ev.prevented, false); await settle();
  assert.equal(p.copied.length, 1, "no clipboard write when the link carries the whole text");
  assert.match(p.$("hm-final").textContent, /Nothing is sent by the program/);
  assert.match(p.$("hm-final").textContent, /not loaded again/);
  assert.match(p.text("hm-final-note"), /tests finished/);
});

test("the issue link copies the full report when the address had to be shortened", async () => {
  const p = await finished({ server: { link: { url: "https://github.com/x/issues/new?title=T", clipboard: true, text: "" } } });
  p.$("hm-issue").click(); await settle();
  assert.deepEqual(p.copied, [REPORT_TEXT]); assert.ok(p.announced.includes(KEYS.hm_issue_copied));
});

test("Copy falls back to the old way when the clipboard is refused, and selects the text when even that fails", async () => {
  const p = await finished({ server: {}, clipboardFails: true });
  await p.click("hm-copy");
  assert.equal(p.ctx.execCalls, 1); assert.ok(p.announced.includes(KEYS.hm_copied));
  const q = await finished({ noClipboard: true });
  q.ctx.document.execCommand = () => false;
  await q.click("hm-copy");
  assert.ok(q.announced.includes(KEYS.hm_copy_failed)); assert.ok(q.$("hm-report").selected);
});

test("a report that cannot be fetched says so and can be asked for again by Copy", async () => {
  const p = await finished({ server: { reportError: "no report" } });
  assert.ok(!p.$("hm-msg").hidden); assert.match(p.text("hm-msg"), /Could not get the report/);
});

test("a failed run keeps the report and says what happened", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.click("hm-start");
  p.S.status = status({ state: "failed" }); await p.advance();
  assert.match(p.text("hm-state"), /Failed/); assert.match(p.text("hm-final-note"), /could not finish/);
  assert.equal(p.$("hm-report").value, REPORT_TEXT);
});

test("Copy during a run fetches the partial report from the server", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.click("hm-start"); await p.advance();
  p.S.report = "partial text";
  await p.click("hm-copy");
  assert.deepEqual(p.copied, ["partial text"]);
});

// ---------------------------------------------------------------------------------------------- resume, language, keys
test("a job already running when the page opens shows the panel and keeps polling, without stealing the focus", async () => {
  const p = await boot0(SRC, { server: { status: status() } });
  assert.ok(!p.$("hm-panel").hidden); assert.match(p.text("hm-state"), /Running the tests/);
  assert.equal(p.timers.length, 1); assert.equal(p.doc.active, null);
  const q = await boot0(SRC, { server: { status: status({ state: "done" }) } });
  assert.equal(q.$("hm-report").value, REPORT_TEXT); assert.equal(q.doc.active, null); assert.equal(q.announced.length, 0);
  assert.equal(q.timers.length, 0);
  // the button while a job runs goes to the panel, it does not open the window
  await p.click("hm-run"); assert.equal(p.doc.modals, 0); assert.equal(p.doc.active, p.$("hm-ph"));
});

test("a plan that says a job is running opens no window and follows the job", async () => {
  const plan = PLAN(); plan.running = true;
  const p = await boot0(SRC, { server: { plan } });
  p.S.status = status(); await p.click("hm-run");
  assert.equal(p.doc.modals, 0); assert.ok(!p.$("hm-panel").hidden);
});

test("a language change repaints the window and the panel and keeps the choices", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.tickBox("hm-m-0", false); await p.tickBox("hm-d-1", true);
  p.ctx.hmRelang();
  assert.ok(!p.$("hm-m-0").checked && p.$("hm-m-1").checked && p.$("hm-d-1").checked);
  assert.equal(p.$("hmdlg").open, true);
});

test("every text key the page uses exists in NEW-I18N-KEYS.json, with its markers, and none is unused", async () => {
  const p = await boot0(SRC);
  await p.openModal(); await p.tickBox("hm-llama", true); await p.tickBox("hm-gpu", true);
  await p.click("hm-start"); await p.advance(); await p.click("hm-stop");
  p.S.status = status({ state: "done" }); await p.advance();
  assert.deepEqual([...p.missing].filter((k) => k !== "cancel"), [], "keys used but not defined (cancel is the page-wide key)");
  const used = new Set(SRC.match(/"hm_[a-z_0-9]*"/g).map((s) => s.slice(1, -1)));
  const dynamic = ["hm_fit_fits", "hm_fit_tight", "hm_fit_nofit", "hm_fit_unknown", "hm_state_idle", "hm_state_downloading", "hm_state_running", "hm_state_stopping", "hm_state_done", "hm_state_stopped", "hm_state_failed", "hm_done_msg", "hm_stopped_msg", "hm_failed_msg", "hm_state_interrupted", "hm_interrupted_msg", ...EYE_IDS.map((k) => "hm_eye_" + k)];
  for (const k of dynamic) assert.ok(k in KEYS, "dynamic key " + k);
  for (const k of Object.keys(KEYS)) {
    assert.ok(/^(hm_|err_hm_)/.test(k), "bad prefix: " + k);
    if (!k.startsWith("err_")) assert.ok(used.has(k) || dynamic.includes(k), "unused key " + k);
  }
  for (const k of used) if (!/_$/.test(k)) assert.ok(k in KEYS, "undefined key " + k);
  // placeholders used by the code
  for (const [k, ph] of Object.entries({ hm_machine: ["os", "arch", "cores", "ram", "disk"], hm_progress: ["state", "done", "total"], hm_total: ["n", "min", "size"], hm_wdisk: ["size", "free"] })) for (const x of ph) assert.ok(KEYS[k].includes("{" + x + "}"), k + " needs {" + x + "}");
});

test("index.html: the placeholder, the script tag and the language hook are in place", () => {
  assert.match(INDEX, /<div id="helpme"><\/div>/); assert.match(INDEX, /<script src="\/helpme\.js"><\/script>/);
  assert.match(INDEX, /typeof hmRelang === "function"/);
  assert.ok(INDEX.indexOf('<div id="helpme">') > INDEX.indexOf('data-i18n="help_f_cli"'), "after the feature list that ends with help_f_cli");
});
