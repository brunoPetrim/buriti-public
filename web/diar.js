// Who spoke (a70, ROADMAP item 150): a card on the Create audio screen (#diar-screen). The user picks a recording; this page decodes it to 16 kHz mono
// (the same helpers as the audio attachments) and sends it to the local transcription route with response_format=diarized_json. The answer is a
// transcript with one speaker per line; the speakers are called A, B, C and the user can give them names. Names stay in this page only: nothing is
// saved, and nothing leaves the computer.
// The two model files are a small download shown here (/api/diar/*), with their licences and credits (one of them, CC BY 4.0, asks for the credit).
// All DOM is built with h(). Accessibility: real buttons; a button that cannot be used now is aria-disabled with the reason in visible text;
// progress and results go through announce(); every name field has a label.
(function () {
  "use strict";
  const RATE = 16000, MAX_S = 600, MAX_FILE = 200 * 1024 * 1024, MIN_SAMPLES = RATE, TICK_MS = 1500, MOST = 10;
  const ACTIVE_DL = "running";

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(typeof t === "function" ? t(k) : k, o);

  // ---------- pure helpers (tested in tools/diar.test.js)
  // the pieces of the answer as lines: pieces in a row of the same speaker become one line
  function linesOf(body) {
    const out = [];
    for (const s of (body && Array.isArray(body.segments) ? body.segments : [])) {
      const text = String(s && s.text || "").trim();
      if (!text) continue;
      const last = out[out.length - 1];
      if (last && last.speaker === s.speaker) { last.text += " " + text; last.end = Number(s.end) || last.end; }
      else out.push({ speaker: String(s.speaker), start: Number(s.start) || 0, end: Number(s.end) || 0, text });
    }
    return out;
  }
  // the speakers in the order in which they talk, with their seconds of talk
  function speakersOf(lines) {
    const m = new Map();
    for (const l of lines) m.set(l.speaker, (m.get(l.speaker) || 0) + Math.max(0, l.end - l.start));
    return [...m].map(([id, seconds]) => ({ id, seconds }));
  }
  function clock(s) {
    const n = Math.max(0, Math.floor(Number(s) || 0)), h = Math.floor(n / 3600), m = Math.floor(n / 60) % 60, z = String(n % 60).padStart(2, "0");
    return h ? h + ":" + String(m).padStart(2, "0") + ":" + z : m + ":" + z;
  }
  // the name on show: the one the user typed, or "Speaker A"
  function nameOf(id, names, fallback) {
    const n = names && typeof names[id] === "string" ? names[id].replace(/\s+/g, " ").trim() : "";
    return n || fallback(id);
  }
  function asText(lines, names, fallback) {
    return lines.map((l) => "[" + clock(l.start) + "] " + nameOf(l.speaker, names, fallback) + ": " + l.text).join("\n");
  }
  // why Start is off (a text key; empty = it can start)
  function whyNot(s) {
    if (!s.model) return "diar_why_loading";
    if (s.model.installing) return "diar_why_installing";
    if (!s.model.installed) return "diar_why_no_model";
    if (!s.file) return "diar_why_no_file";
    return "";
  }
  // which text to show for a refused request
  function errorKey(status, error) {
    const type = error && typeof error === "object" ? String(error.type || "") : "";
    if (type === "speaker_model_not_ready") return "diar_why_no_model";
    if (type === "model_not_ready") return "diar_err_no_whisper";
    if (status === 413) return "diar_err_big";
    if (error && /Whisper engine/i.test(String(error.message || ""))) return "diar_err_need_whisper";
    return "diar_err_failed";
  }
  const pure = { linesOf, speakersOf, clock, nameOf, asText, whyNot, errorKey };
  if (typeof module !== "undefined" && module.exports) module.exports = pure;
  if (typeof window !== "undefined") window.diarPure = pure;
  if (typeof document === "undefined") return;

  // ---------- state
  let MODEL = null, FILE = null, LINES = null, NAMES = {}, STOP = null, WAS = "", SIG = "", ui = null, startedAt = 0;
  const speakerWord = (id) => (id === "unknown" ? T("diar_unknown") : T("diar_speaker", { id }));

  const CSS = "#diar-screen { margin-top:24px; } #diar-screen .diar-row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0; }"
    + " #diar-screen .btn[aria-disabled=true] { opacity:1; background:var(--card); color:var(--muted); border:1px dashed var(--field); cursor:not-allowed; }"
    + " #diar-screen .diar-file { overflow-wrap:anywhere; } #diar-screen .diar-lines { list-style:none; margin:8px 0; padding:0; }"
    + " #diar-screen .diar-lines li { padding:6px 0; border-top:1px solid var(--line); overflow-wrap:anywhere; } #diar-screen .diar-time { color:var(--muted); font-size:.85rem; }"
    + " #diar-screen fieldset { border:1px solid var(--line); border-radius:8px; margin:8px 0; padding:8px 12px; } #diar-screen fieldset input { max-width:100%; }";

  const btn = (onclick, cls) => h("button", { type: "button", class: "btn sm " + (cls || ""), onclick });
  const setText = (el, s) => { if (el.textContent !== s) el.textContent = s; };
  const mb = (b) => (b / 1e6).toFixed(1) + " MB";

  function showErr(msg) { ui.err.textContent = msg; ui.err.hidden = !msg; if (msg) announce(msg); }
  const routeErr = (e) => { if (e && e.name === "SessionError") return; showErr((typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("diar_err_failed", { msg: "" })); };

  function build(root) {
    ui = {};
    ui.title = h("h3", { id: "diar-h" });
    ui.intro = h("p", { class: "hint" });
    ui.model = h("div", { class: "diar-model" });
    ui.input = h("input", { type: "file", id: "diar-input", accept: "audio/*,.wav,.mp3,.ogg,.oga,.opus,.m4a", hidden: "", tabindex: "-1", onchange: onPick });
    ui.pick = btn(() => ui.input.click(), "sec");
    ui.file = h("span", { class: "diar-file" });
    ui.peopleLab = h("label", { for: "diar-people" });
    ui.people = h("select", { id: "diar-people" }, h("option", { value: "" }), ...Array.from({ length: MOST }, (_, i) => h("option", { value: String(i + 1) }, String(i + 1))));
    ui.start = btn(start);
    ui.start.setAttribute("aria-describedby", "diar-why");
    ui.stop = btn(() => { if (STOP) STOP.abort(); }, "sec");
    ui.stop.hidden = true;
    ui.why = h("p", { class: "hint", id: "diar-why" });
    ui.line = h("p", { class: "hint" });
    ui.err = h("p", { class: "hint", style: "color:var(--err)", hidden: "" });
    ui.result = h("div", { hidden: "" });
    root.append(h("div", { class: "card", role: "group", "aria-labelledby": "diar-h" }, ui.title, ui.intro, ui.model, ui.input,
      h("div", { class: "diar-row" }, ui.pick, ui.file), h("div", { class: "diar-row" }, ui.peopleLab, ui.people),
      h("div", { class: "diar-row" }, ui.start, ui.stop), ui.why, ui.line, ui.err, ui.result));
  }

  function paintTexts() {
    setText(ui.title, T("diar_heading"));
    setText(ui.intro, T("diar_intro", { max: MAX_S / 60 }));
    setText(ui.pick, T("diar_pick"));
    setText(ui.peopleLab, T("diar_people"));
    ui.people.options[0].textContent = T("diar_people_auto");
    setText(ui.start, T("diar_start"));
    setText(ui.stop, T("diar_stop"));
  }

  function paintModel() {
    if (!MODEL) { ui.model.replaceChildren(h("p", { class: "hint" }, T("diar_why_loading"))); return; }
    const dl = (typeof DL !== "undefined" && DL && DL[MODEL.job]) || null;
    const kids = [h("p", { class: "hint" }, T("diar_experimental"))];
    for (const f of MODEL.files) {
      kids.push(h("p", {}, h("strong", {}, f.name), " ", h("span", { class: "hint" }, mb(f.size) + " · " + f.license)));
      const box = typeof licenceBox === "function" ? licenceBox(f.license, "", f.license_url) : null;
      if (box) kids.push(box);
    }
    // always on show, not behind a button: CC BY 4.0 asks for it
    kids.push(h("p", { class: "hint" }, T("diar_credits")), h("ul", { class: "hint" }, ...MODEL.files.flatMap((f) => f.credits).map((c) => h("li", {}, c))));
    if (MODEL.installed) {
      const b = btn(() => post("/diar/delete").then(refresh).catch(routeErr), "sec");
      b.textContent = T("diar_delete");
      kids.push(h("div", { class: "diar-row" }, h("span", { class: "hint" }, T("diar_installed")), b));
    } else if (MODEL.installing) {
      const pc = dl && dl.total ? Math.min(100, Math.round((100 * (dl.done || 0)) / dl.total)) : 0;
      kids.push(h("p", { class: "hint" }, T("diar_downloading", { percent: pc })));
    } else {
      const b = btn(() => post("/diar/download").then(() => { showErr(""); if (typeof pollDownloads === "function") pollDownloads(); return refresh(); }).catch(routeErr));
      b.textContent = T("diar_download", { size: mb(MODEL.size) });
      kids.push(b);
    }
    // a repaint must not take the keyboard focus away from the button that was just used
    const held = ui.model.contains(document.activeElement);
    ui.model.replaceChildren(...kids);
    if (held) { const b = ui.model.querySelector("button") || ui.pick; b.focus(); }
  }

  function paintControls() {
    setText(ui.file, FILE ? FILE.name : T("diar_no_file"));
    const why = STOP ? "" : whyNot({ model: MODEL, file: FILE });
    if (why || STOP) ui.start.setAttribute("aria-disabled", "true"); else ui.start.removeAttribute("aria-disabled");
    setText(ui.why, why ? T(why) : "");
    ui.stop.hidden = !STOP;
  }

  function paintNames() {
    for (const el of ui.result.querySelectorAll("[data-who]")) setText(el, nameOf(el.getAttribute("data-who"), NAMES, speakerWord));
  }

  function paintResult() {
    if (!LINES) { ui.result.hidden = true; ui.result.replaceChildren(); return; }
    const people = speakersOf(LINES);
    const box = h("fieldset", {}, h("legend", {}, T("diar_names")));
    people.filter((p) => p.id !== "unknown").forEach((p, i) => {
      const id = "diar-name-" + i, inp = h("input", { type: "text", id, maxlength: "60", autocomplete: "off", placeholder: speakerWord(p.id) });
      inp.value = NAMES[p.id] || "";
      inp.oninput = () => { NAMES[p.id] = inp.value; paintNames(); };
      box.append(h("div", { class: "diar-row" }, h("label", { for: id }, T("diar_name_of", { id: p.id, time: clock(p.seconds) })), inp));
    });
    const copy = btn(() => copyMd(asText(LINES, NAMES, speakerWord), copy, "diar_copy"), "sec");
    copy.textContent = T("diar_copy");
    const put = btn(toBox, "sec");
    put.textContent = T("diar_to_box");
    const list = h("ul", { class: "diar-lines" }, ...LINES.map((l) => h("li", {},
      h("strong", { "data-who": l.speaker }, nameOf(l.speaker, NAMES, speakerWord)), " ", h("span", { class: "diar-time" }, clock(l.start) + " - " + clock(l.end)), h("div", {}, l.text))));
    ui.result.replaceChildren(h("p", { class: "hint" }, T("diar_check")), box, h("div", { class: "diar-row" }, copy, put), list);
    ui.result.hidden = false;
  }

  function toBox() {
    const box = document.getElementById("input"), text = asText(LINES, NAMES, speakerWord);
    if (!box) return;
    box.value = window.tsPure ? window.tsPure.mergeText(box.value, text) : text;
    box.dispatchEvent(new Event("input", { bubbles: true })); // the token meter and the send button follow what is typed
    announce(T("diar_in_box"));
    setText(ui.line, T("diar_in_box"));
  }

  function onPick(e) {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!f) return;
    showErr("");
    if (f.size > MAX_FILE) { showErr(T("diar_err_big")); return; }
    FILE = f;
    paintControls();
    announce(T("diar_picked", { name: f.name }));
  }

  // decoded here to the only shape the server takes; mediaDuration and wavFrom are the page's own
  async function toWav(f) {
    const long = await mediaDuration(f);
    if (long != null && long > MAX_S + 0.5) throw new Error("long");
    const buf = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await f.arrayBuffer());
    if (buf.sampleRate !== RATE) throw new Error("rate");
    if (buf.length > MAX_S * RATE) throw new Error("long");
    if (buf.length < MIN_SAMPLES) throw new Error("short");
    return wavFrom(buf);
  }

  async function start() {
    if (ui.start.getAttribute("aria-disabled") === "true") return;
    showErr("");
    STOP = new AbortController(); startedAt = Date.now();
    paintControls(); setText(ui.line, T("diar_working", { time: clock(0) })); announce(T("diar_started"));
    try {
      let wav;
      try { wav = await toWav(FILE); } catch (e) {
        const why = e && e.message;
        showErr(T(why === "long" ? "diar_err_long" : why === "short" ? "diar_err_short" : "diar_err_decode", { name: FILE.name, max: MAX_S / 60 }));
        return;
      }
      const fd = new FormData();
      fd.append("file", new Blob([wav], { type: "audio/wav" }), "audio.wav");
      fd.append("model", "buriti");
      fd.append("response_format", "diarized_json");
      if (ui.people.value) fd.append("num_speakers", ui.people.value);
      const r = await fetch("/api/transcribe", { method: "POST", headers: { "X-Buriti-Token": TOKEN }, body: fd, signal: STOP.signal });
      if (r.status === 401) { sessionExpired(); return; }
      let body = null;
      try { body = await r.json(); } catch (e) { if (e && e.name === "AbortError") throw e; }
      if (!r.ok) {
        const err = body && body.error;
        showErr(T(errorKey(r.status, err), { msg: (err && err.message) || r.statusText || String(r.status) }));
        return;
      }
      const lines = linesOf(body);
      if (!lines.length) { showErr(T("diar_empty")); return; }
      LINES = lines; NAMES = {};
      paintResult();
      announce(T("diar_done", { n: speakersOf(lines).length }));
    } catch (e) {
      if (e && e.name === "AbortError") announce(T("diar_stopped")); else showErr(T("diar_err_failed", { msg: String((e && e.message) || e) }));
    } finally {
      // the button that had the focus goes away: give it to Start
      const held = document.activeElement === ui.stop;
      STOP = null; setText(ui.line, ""); paintControls();
      if (held) ui.start.focus();
    }
  }

  async function refresh() {
    MODEL = await (await api("/diar/model")).json();
    const dl = (typeof DL !== "undefined" && DL && DL[MODEL.job]) || null;
    const now = MODEL.installed ? "installed" : MODEL.installing ? ACTIVE_DL : "none";
    if (WAS === ACTIVE_DL && now === "installed") announce(T("diar_installed"));
    if (WAS === ACTIVE_DL && now === "none" && dl && dl.state === "error") routeErr({ message: dl.message });
    WAS = now;
    const sig = JSON.stringify([now, now === ACTIVE_DL && dl ? dl.done : 0]);
    if (sig !== SIG) { SIG = sig; paintModel(); paintControls(); }
  }

  function visible() {
    const sec = document.getElementById("s-aud");
    return !!sec && sec.classList.contains("on");
  }
  async function loop() {
    try {
      if (STOP) setText(ui.line, T("diar_working", { time: clock((Date.now() - startedAt) / 1000) }));
      if (visible() && (!MODEL || !STOP)) await refresh();
    } catch (e) { /* the next tick tries again */ }
    setTimeout(loop, TICK_MS);
  }

  function init() {
    const root = document.getElementById("diar-screen");
    if (!root || ui) return;
    const css = document.createElement("style"); css.textContent = CSS; document.head.append(css);
    build(root); paintTexts(); paintModel(); paintControls();
    setTimeout(loop, TICK_MS);
  }
  // a language change: the texts come from t(), so they are painted again (the names the user typed stay)
  window.diarRelang = function () { if (ui) { paintTexts(); paintModel(); paintControls(); paintResult(); } };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
