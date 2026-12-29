// "Transcribe audio" in the chat (A35-DECIDE, ROADMAP item 64d): a button on the message row. The user picks an audio file; this page decodes it to
// 16 kHz mono 16-bit WAV (Web Audio, like the audio attachments), sends it to the local transcription route (POST /api/transcribe, the same code as
// /v1/audio/transcriptions, whichever engine Settings chose: Whisper or an audio model) and puts the text in the message box for the user to read and
// fix. It NEVER sends the message by itself. Nothing leaves the computer; the audio is not kept.
// Accessibility: a real <button>, progress and results through announce(), errors in the attachment note (role status of the page), focus goes to the box.
(function () {
  "use strict";
  const RATE = 16000, MAX_S = 600, MAX_FILE = 20 * 1024 * 1024, MIN_SAMPLES = RATE / 10;

  // ---------- pure helpers (checked by tools/transcribe-chat.test.js)
  // the text that goes in the box: after what is already typed (on a new line), or alone
  function mergeText(current, text) {
    const x = String(text == null ? "" : text).trim();
    if (!x) return String(current == null ? "" : current);
    const c = String(current == null ? "" : current);
    if (!c.trim()) return x;
    return c.replace(/\s+$/, "") + "\n" + x;
  }
  // the text of an answer of the route: { text } (the json format); anything else is "no text"
  function textOf(body) { return body && typeof body.text === "string" ? body.text.trim() : ""; }
  // which text key to show for a failed call (status and the OpenAI-shaped error of the server); "ts_failed" carries the server's message
  function errorKey(status, error) {
    const e = error && typeof error === "object" ? error : { message: String(error == null ? "" : error) };
    const m = String(e.message || "").toLowerCase(), code = String(e.code || e.type || ""); // the server puts the word in `type` and sends `code: null`
    if (status === 413) return "ts_toolarge";
    if (status === 409 && code === "model_not_ready") return "ts_not_ready";
    if (m.includes("does not accept audio") || m.includes("need the whisper")) return "ts_no_engine";
    if (m.includes("too short")) return "ts_short";
    return "ts_failed";
  }
  // a file is refused before anything is decoded when it is far too large
  function tooBig(size) { return !(size >= 0) || size > MAX_FILE; }
  // the checks on the decoded audio: "long", "short" or "" (ok)
  function lengthProblem(samples) {
    if (samples > MAX_S * RATE) return "long";
    if (samples < MIN_SAMPLES) return "short";
    return "";
  }
  const pure = { mergeText, textOf, errorKey, tooBig, lengthProblem, MAX_S, MAX_FILE };
  if (typeof module !== "undefined" && module.exports) module.exports = pure;
  if (typeof window !== "undefined") window.tsPure = pure;

  const btn = typeof document !== "undefined" && document.getElementById("ts-btn");
  const pick = typeof document !== "undefined" && document.getElementById("ts-input");
  if (!btn || !pick) return;
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  let busy = false;

  // decoded here to the only shape the server takes; wavFrom and mediaDuration are the page's own (the audio attachments use them too)
  async function toWav(f) {
    const long = await mediaDuration(f);
    if (long != null && long > MAX_S + 0.5) throw new Error("long");
    const buf = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await f.arrayBuffer());
    if (buf.sampleRate !== RATE) throw new Error("rate");
    const bad = lengthProblem(buf.length);
    if (bad) throw new Error(bad);
    return wavFrom(buf);
  }

  async function run(f) {
    const name = f.name || "audio";
    setNote("");
    if (tooBig(f.size)) { reject(sub(t("ts_toolarge"), { name, mb: Math.round(MAX_FILE / 1048576) })); return; }
    busy = true; btn.disabled = true; btn.setAttribute("aria-busy", "true");
    announce(sub(t("ts_busy"), { name }));
    try {
      let wav;
      try { wav = await toWav(f); } catch (e) {
        const key = e && e.message === "long" ? "att_audio_long" : e && e.message === "short" ? "att_audio_short" : "att_audio_fail";
        reject(sub(t(key), { name, max: MAX_S / 60 }));
        return;
      }
      const fd = new FormData();
      fd.append("file", new Blob([wav], { type: "audio/wav" }), "audio.wav");
      fd.append("model", "buriti");
      let r;
      try { r = await fetch("/api/transcribe", { method: "POST", headers: { "X-Buriti-Token": TOKEN }, body: fd }); } catch (e) { reject(sub(t("ts_failed"), { msg: String((e && e.message) || e) })); return; }
      if (r.status === 401) { sessionExpired(); return; }
      let body = null;
      try { body = await r.json(); } catch { /* not JSON */ }
      if (!r.ok) {
        const err = body && body.error;
        const msg = err && typeof err === "object" ? err.message : err;
        reject(sub(t(errorKey(r.status, err)), { name, msg: msg || r.statusText || String(r.status), mb: Math.round(MAX_FILE / 1048576) }));
        return;
      }
      const text = textOf(body);
      if (!text) { reject(t("ts_empty")); return; }
      const box = document.getElementById("input");
      box.value = mergeText(box.value, text);
      box.dispatchEvent(new Event("input", { bubbles: true })); // the token meter and the send button follow what is typed
      box.focus();
      announce(t("ts_done"));
    } finally {
      busy = false; btn.disabled = false; btn.removeAttribute("aria-busy");
    }
  }

  btn.onclick = () => { if (!busy) pick.click(); };
  pick.onchange = async (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (f) await run(f);
    if (!document.getElementById("input").matches(":focus")) btn.focus();
  };
})();
