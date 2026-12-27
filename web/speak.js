// Read an answer aloud (0.9.1): the speaker button under an answer of the chat. It uses the voice models of the "Audio generation" tab
// (the server runs Buriti's own engine, `/api/audiogen/*`); nothing leaves the computer and the speech is NOT written to the list of speeches
// (`keep: false`): it lives in the server's memory until the next speech and in a blob URL here until it ends.
// The model, the voice and the speed come from the settings (`speak_model`, `speak_voice`, `speak_speed`); with an empty model the smallest
// installed voice model speaks (Nano before Pico before Mini: the fastest). Only a click starts it (no automatic reading).
// All DOM is built with h(); the text of the answer is never put in an address, a log or an announcement.
// Accessibility: a real button with an accessible name and a tooltip, aria-pressed while it speaks, state by announce() only when it changes.
(function () {
  "use strict";
  const MAX_CHARS = 4000;          // the server refuses more (`err_tts_text_too_long`)
  const POLL_MS = 300;
  // Portuguese is spoken by Canora when it is installed (owner, 2026-12-27: the only one that sounds Brazilian; slower than the Kitten voices)
  const PT_VOICE = "canora-portuguese";
  const PREFERENCE = ["kitten-tts-2-nano-pt", "kitten-tts-2-pico-pt", "kitten-tts-2-mini-pt", "canora-portuguese"];

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => (typeof t === "function" ? sub(t(k), o) : k);

  // ---------- the text that is spoken: the answer without the marks that are not words
  function cleanForSpeech(md) {
    let s = String(md == null ? "" : md);
    s = s.replace(/<think>[\s\S]*?<\/think>/gi, " ");          // the reasoning block
    s = s.replace(/<think>[\s\S]*$/i, " ");                    // an unfinished one
    s = s.replace(/```[\s\S]*?```/g, " ");                     // fenced code is not read
    s = s.replace(/```[\s\S]*$/g, " ");                        // an unfinished fence
    s = s.replace(/~~~[\s\S]*?~~~/g, " ");
    s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");            // a picture: its description
    s = s.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1");             // a link: its text
    s = s.replace(/<(https?:[^>\s]+)>/gi, " ");
    s = s.replace(/https?:\/\/\S+/gi, " ");                    // a bare address is not read
    s = s.replace(/<[^>\n]{1,200}>/g, " ");                    // a tag
    s = s.replace(/`([^`\n]*)`/g, "$1");                       // inline code: the words
    s = s.replace(/^\s{0,3}#{1,6}\s*/gm, "");                  // headings
    s = s.replace(/^\s{0,3}>+\s?/gm, "");                      // quotes
    s = s.replace(/^\s*[-*+]\s+/gm, "");                       // bullets
    s = s.replace(/^\s*\d{1,3}[.)]\s+/gm, "");                 // numbered lists
    s = s.replace(/^\s*[-*_=]{3,}\s*$/gm, " ");                // rules
    s = s.replace(/^\s*\|?[\s:|-]{3,}\|?\s*$/gm, " ");         // the line under a table header
    s = s.replace(/\|/g, ", ");                                // a table cell
    s = s.replace(/(\*\*|__)(.*?)\1/g, "$2");                  // bold
    s = s.replace(/(^|[\s(])([*_])([^*_\n]+)\2(?=$|[\s).,;:!?])/g, "$1$3"); // italic
    s = s.replace(/~~([^~\n]*)~~/g, "$1");
    s = s.replace(/[*_#`~]+/g, " ");                           // what is left of the marks
    s = s.replace(/[ \t]+/g, " ").replace(/\s*\n\s*/g, "\n").replace(/\n{2,}/g, "\n\n").trim();
    return s;
  }
  // the text cut at the end of a sentence below the limit (the server takes MAX_CHARS); `cut` says it was shortened
  function limitText(s, max) {
    max = max || MAX_CHARS;
    if (s.length <= max) return { text: s, cut: false };
    const head = s.slice(0, max);
    const at = Math.max(head.lastIndexOf(". "), head.lastIndexOf("! "), head.lastIndexOf("? "), head.lastIndexOf("\n"));
    return { text: (at > max * 0.5 ? head.slice(0, at + 1) : head).trim(), cut: true };
  }

  // ---------- sentence by sentence (R92a): a plain rule, a pure function
  // A sentence ends at . ! ? (also the ellipsis and the CJK marks) followed by a space or the end, or at a newline. A dot between digits
  // (3.14), inside a word (a.b) or after a short title or a single capital letter (Dr. Silva, J. Silva) is not an end. Pieces shorter than
  // `min` join the next one (the first piece may be shorter: `firstMin`, so the voice starts early); pieces longer than `max` are cut at
  // a comma, a semicolon, a colon or a space. The speech engine loads its model for each request, so many tiny pieces would cost more
  // than they save: that is the reason for a minimum.
  const MIN_PIECE = 60, FIRST_MIN = 24, MAX_PIECE = 300;
  const ABBREV = new Set(["dr", "dra", "sr", "sra", "srta", "mr", "mrs", "ms", "prof", "profa", "vs", "etc", "ex", "eg", "ie", "st", "sto", "sta", "av", "no"]);
  function isAbbrev(line, start, dot) {
    const m = /(\p{L}+)$/u.exec(line.slice(start, dot));
    if (!m) return false;
    const w = m[1];
    if (ABBREV.has(w.toLowerCase())) return true;
    return w.length === 1 && w === w.toUpperCase() && w !== w.toLowerCase();
  }
  function cutLong(piece, max) {
    const out = [];
    let rest = piece;
    while (rest.length > max) {
      const head = rest.slice(0, max);
      let at = -1;
      for (const sep of [", ", "; ", ": ", " "]) { const k = head.lastIndexOf(sep); if (k > max * 0.4) { at = k + (sep === " " ? 0 : 1); break; } }
      if (at < 0) at = max;
      out.push(rest.slice(0, at).trim());
      rest = rest.slice(at).trim();
    }
    if (rest) out.push(rest);
    return out.filter(Boolean);
  }
  function splitSentences(text, opt) {
    const min = opt && opt.min > 0 ? opt.min : MIN_PIECE;
    const firstMin = opt && opt.firstMin > 0 ? opt.firstMin : Math.min(FIRST_MIN, min);
    const max = opt && opt.max > 0 ? opt.max : MAX_PIECE;
    const raw = [];
    for (const line of String(text == null ? "" : text).replace(/\r/g, "").split("\n")) {
      const s = line.trim();
      if (!s) continue;
      let start = 0;
      for (let i = 0; i < s.length; i++) {
        const c = s[i];
        let end = -1;
        if (c === "\u3002" || c === "\uff01" || c === "\uff1f") end = i + 1;
        else if (c === "." || c === "!" || c === "?" || c === "\u2026") {
          let j = i + 1;
          while (j < s.length && ".!?\u2026".includes(s[j])) j++;
          while (j < s.length && "\"'\u201d\u2019\u00bb)]".includes(s[j])) j++;
          if ((j >= s.length || /\s/.test(s[j])) && !(c === "." && j === i + 1 && isAbbrev(s, start, i))) end = j;
          i = j - 1;
        }
        if (end > 0) { const p = s.slice(start, end).trim(); if (p) raw.push(p); start = end; i = Math.max(i, end - 1); }
      }
      const tail = s.slice(start).trim();
      if (tail) raw.push(tail);
    }
    const joined = [];
    let buf = "";
    for (const p of raw) {
      buf = buf ? buf + " " + p : p;
      if (buf.length >= (joined.length ? min : firstMin)) { joined.push(buf); buf = ""; }
    }
    if (buf) { if (joined.length && buf.length < min) joined[joined.length - 1] += " " + buf; else joined.push(buf); }
    const out = [];
    for (const p of joined) out.push(...cutLong(p, max));
    return out;
  }

  // ---------- which language is spoken
  // the language of the text, by the commonest small words of a few languages; null when it is not clear (then the language of the screen is used).
  // Returns the code the server takes: "pt-BR" for Portuguese, the two-letter code of the others.
  const STOP = {
    en: "the and of to is are was were it that this with for you not have has be as on at by from or can will would there their what which about your they but if so do does".split(" "),
    pt: "o a os as de da do das dos em no na nos nas um uma uns umas que e é são foi com para por não mais como mas se ao aos você voce seu sua tem têm ser está estão muito também ou já".split(" "),
    es: "el la los las de del en un una unos unas que y es son fue con para por no más como pero si al usted su sus tiene ser está están muy también o ya".split(" "),
    fr: "le la les des du de un une et est sont était avec pour par ne pas plus comme mais si au aux vous votre son sa ses il elle ce cette très aussi ou déjà".split(" "),
    de: "der die das den dem des und ist sind war mit für von nicht mehr wie aber wenn zu ein eine einer einem sie ihr sein sehr auch oder schon".split(" "),
    it: "il lo la i gli le di del della dei delle in un una e è sono era con per non più come ma se al lei suo sua molto anche o già".split(" "),
  };
  function detectLang(text) {
    const words = String(text || "").toLowerCase().match(/[\p{L}]+/gu) || [];
    if (words.length < 6) return null;
    const score = {};
    for (const [l, list] of Object.entries(STOP)) { const set = new Set(list); score[l] = words.reduce((n, w) => n + (set.has(w) ? 1 : 0), 0); }
    const r = Object.entries(score).sort((a, b) => b[1] - a[1]);
    if (r[0][1] < 3 || r[0][1] < r[1][1] * 1.5) return null;
    return r[0][0] === "pt" ? "pt-BR" : r[0][0];
  }
  const baseOf = (l) => String(l || "").replace("_", "-").toLowerCase().split("-")[0];
  // the code to send for this entry and language, or "" when it does not speak it: an exact code ("pt-BR"); a plain code ("en") also matches the
  // regional code the entry lists ("en-US", "es-ES": send the entry's own); a Supertonic entry lists plain codes and speaks their regions, like the server
  function matchLang(e, lang) {
    const want = String(lang || "").replace("_", "-").toLowerCase();
    if (!want) return "";
    const ls = (e.langs || []).map(String);
    const exact = ls.find((l) => l.toLowerCase() === want);
    if (exact) return exact;
    if (!want.includes("-")) { const reg = ls.find((l) => baseOf(l) === want); if (reg) return reg; }
    if (String(e.id || "").startsWith("supertonic") && ls.some((l) => l.toLowerCase() === baseOf(want))) return lang;
    return "";
  }
  const speaksLang = (e, lang) => !!matchLang(e, lang);
  const toCode = (ui) => (ui === "pt" ? "pt-BR" : ui || "");

  // ---------- which voice speaks
  // the entries of GET /audiogen/models that can speak now; `settings` has speak_model / speak_voice / speak_speed
  // `opts` = { lang: the language of the text (or ""), ui: the language of the screen }; without it the choice ignores languages (the old rule)
  function pick(entries, settings, opts) {
    const ok = (entries || []).filter((e) => e && e.installed && e.available !== false);
    if (!ok.length) return null;
    const want = settings && settings.speak_model;
    let lang = "";
    let pool = ok;
    if (opts) {
      // the language of the text first, then the one of the screen, else whatever is installed
      for (const l of [opts.lang, toCode(opts.ui)]) {
        if (!l) continue;
        const sp = ok.filter((x) => speaksLang(x, l));
        if (sp.length) { lang = l; pool = sp; break; }
      }
    }
    let e = want ? pool.find((x) => x.id === want) : null;
    if (!e && lang && baseOf(lang) === "pt") e = pool.find((x) => x.id === PT_VOICE) || null;
    if (!e) { for (const id of PREFERENCE) { e = pool.find((x) => x.id === id); if (e) break; } }
    if (!e) e = pool[0];
    if (opts) lang = (lang && matchLang(e, lang)) || (e.langs && e.langs[0]) || "pt-BR";
    const voices = e.voices || [];
    const v = settings && settings.speak_voice ? voices.find((x) => x.id === settings.speak_voice) : null;
    const sp = Number(settings && settings.speak_speed);
    const out = { model: e.id, voice: (v || voices[0] || {}).id || "", speed: sp >= 0.5 && sp <= 2 ? Math.round(sp * 100) / 100 : 1 };
    if (opts) out.lang = lang;
    return out;
  }

  // ---------- one speech at a time on the whole page
  let CUR = null;      // { btn, id, audio, url, stopped }
  // the line next to the button: what is happening (preparing) or what went wrong, so a click always shows a result; announce() repeats it for a screen reader
  function say(btn, msg, isErr) {
    const el = btn && btn._status;
    if (el) { el.textContent = msg || ""; el.hidden = !msg; el.classList.toggle("err", !!isErr); }
    if (msg) announce(msg);
  }
  function paint(btn, state) {
    btn.setAttribute("data-state", state);
    if (btn._status && state !== "idle") { btn._status.textContent = state === "loading" ? T("spk_wait") : ""; btn._status.hidden = state !== "loading"; btn._status.classList.remove("err"); }
    else if (btn._status && !btn._status.classList.contains("err")) { btn._status.textContent = ""; btn._status.hidden = true; }
    const busy = state === "loading", on = state === "playing";
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    const label = on ? T("spk_stop") : busy ? T("spk_wait") : T("spk_read");
    btn.setAttribute("aria-label", label);
    btn.setAttribute("data-tip", label);
    btn.classList.toggle("on", on || busy);
  }
  function end(cur, state) {
    if (!cur) return;
    cur.stopped = true;
    if (cur.wake) { try { cur.wake(); } catch (e) { /* ignore */ } }
    if (cur.audio) { try { cur.audio.pause(); } catch (e) { /* ignore */ } cur.audio.removeAttribute("src"); }
    if (cur.url) { try { URL.revokeObjectURL(cur.url); } catch (e) { /* ignore */ } cur.url = ""; }
    paint(cur.btn, state || "idle");
    if (CUR === cur) CUR = null;
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const isSession = (e) => !!e && e.name === "SessionError";
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("spk_err");

  // one piece of speech: starts the job, waits for it, returns the audio. `cur.synthing` says a job of the server is in flight (a stop cancels it).
  async function synth(cur, choice, text) {
    if (cur.stopped) throw new Error("stopped");
    cur.synthing = true;
    try {
      const st = await (await post("/audiogen/speak", { model: choice.model, text, voice: choice.voice, lang: choice.lang, speed: choice.speed, keep: false })).json();
      cur.id = st.id;
      for (let i = 0; i < 8000 && !cur.stopped; i++) {                     // about 40 min at most
        await sleep(POLL_MS);
        if (cur.stopped) throw new Error("stopped");
        const j = await (await api("/audiogen/jobs")).json();
        const job = (j.jobs || []).find((x) => x.id === st.id);
        if (!job) continue;
        if (job.state === "done") break;
        if (job.state === "error" || job.state === "stopped" || job.state === "failed" || job.error) throw new Error(job.error ? (typeof tm === "function" ? tm(job.error) : job.error) : "stopped");
      }
      if (cur.stopped) throw new Error("stopped");
      return await (await api("/audiogen/file/" + encodeURIComponent(st.id))).blob();
    } finally { cur.synthing = false; }
  }
  // plays one blob; resolves when it ends (also when the speech is stopped: `cur.wake`)
  function playBlob(cur, blob) {
    return new Promise((resolve, reject) => {
      if (cur.url) { try { URL.revokeObjectURL(cur.url); } catch (e) { /* ignore */ } }
      cur.url = URL.createObjectURL(blob);
      const a = new Audio(cur.url);
      cur.audio = a; cur.wake = resolve;
      a.onended = () => resolve();
      a.onerror = () => reject(new Error("audio"));
      const r = a.play(); if (r && r.catch) r.catch(() => reject(new Error("audio")));
    });
  }

  async function toggle(btn, rawText) {
    if (CUR && CUR.btn === btn) {                      // a second click stops
      const was = CUR;
      if (was.synthing) { try { await post("/audiogen/stop"); } catch (e) { /* the job may be over */ } }
      end(was, "idle"); say(btn, T("spk_stopped")); return;
    }
    if (CUR) { const old = CUR; if (old.synthing) { try { await post("/audiogen/stop"); } catch (e) { /* ignore */ } } end(old, "idle"); }
    const cur = { btn, id: "", audio: null, url: "", stopped: false, synthing: false, wake: null };
    CUR = cur; paint(btn, "loading");
    try {
      const cat = await (await api("/audiogen/models")).json();
      const lim = limitText(cleanForSpeech(rawText));
      const textLang = detectLang(lim.text);
      const choice = pick(cat.entries, typeof SETTINGS !== "undefined" ? SETTINGS : {}, { lang: textLang, ui: typeof LANG !== "undefined" ? LANG : "" });
      if (!choice) { end(cur, "idle"); say(btn, T("spk_need_voice"), true); return; }
      if (!lim.text) { end(cur, "idle"); say(btn, T("spk_nothing"), true); return; }
      if (lim.cut) announce(T("spk_cut"));
      const parts = splitSentences(lim.text);
      // the server makes one speech at a time: piece k+1 is made while piece k plays, never two at once
      let pending = synth(cur, choice, parts[0]); pending.catch(() => {});
      for (let k = 0; k < parts.length; k++) {
        let blob;
        try { blob = await pending; } catch (x) { if (cur.stopped) return; throw x; }
        if (cur.stopped) return;
        if (k + 1 < parts.length) { pending = synth(cur, choice, parts[k + 1]); pending.catch(() => {}); }
        paint(btn, "playing");
        if (k === 0 && textLang && baseOf(choice.lang) !== baseOf(textLang)) say(btn, T("spk_other_lang"), false);
        await playBlob(cur, blob);
        if (cur.stopped) return;
        if (k + 1 < parts.length) paint(btn, "loading");       // the next piece is not ready yet: the button shows the wait
      }
      if (CUR === cur) end(cur, "idle");
    } catch (x) {
      if (cur.stopped) return;
      if (CUR === cur) end(cur, "idle");
      if (x && x.message === "audio") say(btn, T("spk_err"), true);
      else if (!isSession(x)) say(btn, errText(x), true);
    }
  }

  // the button for one answer; `getText` returns the raw (markdown) text of the answer when it is clicked
  function button(getText) {
    const b = h("button", { type: "button", class: "mdbtn spk-btn", "data-tip": "" },
      // a speaker icon, decorative: the name is on the button
      (() => { const ns = "http://www.w3.org/2000/svg"; const svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("width", "16"); svg.setAttribute("height", "16"); svg.setAttribute("aria-hidden", "true"); svg.setAttribute("focusable", "false");
        const p = document.createElementNS(ns, "path"); p.setAttribute("d", "M3 9v6h4l5 4V5L7 9H3zm13.5 3a4.5 4.5 0 0 0-2.5-4.03v8.05A4.5 4.5 0 0 0 16.5 12zM14 3.23v2.06a7 7 0 0 1 0 13.42v2.06a9 9 0 0 0 0-17.54z"); p.setAttribute("fill", "currentColor"); svg.append(p); return svg; })());
    const st = h("span", { class: "spk-status", role: "status" }); st.hidden = true;
    b._status = st;
    paint(b, "idle");
    b.onclick = () => toggle(b, String(getText() || ""));
    return h("span", { class: "spk-wrap" }, b, st);
  }

  // ---------- the settings block (Settings screen): model, voice, speed of the speaker button
  let SETTINGS_CAT = [];
  function fillVoices(sel, entry, want) {
    sel.replaceChildren();
    const auto = document.createElement("option"); auto.value = ""; auto.textContent = T("spk_set_auto"); sel.append(auto);
    for (const v of (entry && entry.voices) || []) { const o = document.createElement("option"); o.value = v.id; o.textContent = v.label || v.id; sel.append(o); }
    sel.value = want && Array.from(sel.options).some((o) => o.value === want) ? want : "";
  }
  async function paintSettings(s) {
    const m = document.getElementById("spkmodel"), v = document.getElementById("spkvoice"), sp = document.getElementById("spkspeed");
    if (!m || !v || !sp) return;
    sp.value = String(s && s.speak_speed >= 0.5 && s.speak_speed <= 2 ? s.speak_speed : 1);
    try { SETTINGS_CAT = ((await (await api("/audiogen/models")).json()).entries || []).filter((e) => e.installed && e.available !== false); } catch (e) { SETTINGS_CAT = []; }
    m.replaceChildren();
    const auto = document.createElement("option"); auto.value = ""; auto.textContent = SETTINGS_CAT.length ? T("spk_set_auto") : T("spk_set_none"); m.append(auto);
    for (const e of SETTINGS_CAT) { const o = document.createElement("option"); o.value = e.id; o.textContent = e.name || e.id; m.append(o); }
    m.value = s && s.speak_model && SETTINGS_CAT.some((e) => e.id === s.speak_model) ? s.speak_model : "";
    const entry = SETTINGS_CAT.find((e) => e.id === m.value) || pick(SETTINGS_CAT, {}) && SETTINGS_CAT.find((e) => e.id === pick(SETTINGS_CAT, {}).model);
    fillVoices(v, entry, s && s.speak_voice);
    m.onchange = () => fillVoices(v, SETTINGS_CAT.find((e) => e.id === m.value) || (pick(SETTINGS_CAT, {}) && SETTINGS_CAT.find((e) => e.id === pick(SETTINGS_CAT, {}).model)), "");
  }

  const api_ = { paintSettings, button, cleanForSpeech, limitText, splitSentences, pick, detectLang, speaksLang, PREFERENCE, MAX_CHARS };
  if (typeof window !== "undefined") window.Speak = api_;
  if (typeof module !== "undefined" && module.exports) module.exports = api_;
})();
