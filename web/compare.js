// Compare (A19-COMPARE-1): the "Compare" screen. The same question goes to two INSTALLED models, one after the other (one model is in memory at a time,
// so the cost is the sum of the loads and of the two answers), and the two answers are shown side by side (stacked on a phone) with the speed of each,
// so the person can choose a model. The work is done by the server (`/api/compare/*`, loopback owner only); this file is only the page. Nothing is
// stored: no chat history, no file. The pure logic (defaults, why Start is off, the numbers, what to announce) is at the top and is exported for
// `tools/compare.test.js`; the DOM part starts after the `module.exports` guard.
// A20-CMPIMG-1: the screen has TWO tabs, "Text" (everything above) and "Images" (two installed image models draw one picture each from the same prompt,
// size and seed, one after the other; routes /api/compare/images/*; nothing is stored, Save is a browser download). The pure logic of the images tab is
// below the text logic and exported too (tools/compare-img.test.js); its DOM part is after the text part.
// Accessibility: real buttons and labelled fields, the answers are put in with textContent (plain text, never HTML), progress goes through announce()
// ONLY when the model or the state changes (never on every poll), the results are rebuilt only when their signature changes, a state is also written
// in words (never only a colour), no <section> inside the screen (the page CSS hides it), a group is a div role="group".
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const DEFAULT_LIMITS = { max_prompt: 8000, max_system: 2000, default_max_tokens: 512, max_tokens: 2048 };

  // the two models the screen starts with: the loaded one first (when it is in the list), then the first other one
  function defaultPick(models, loaded) {
    const list = models || [];
    const a = loaded && list.includes(loaded) ? loaded : list[0] || "";
    const b = list.find((m) => m !== a) || "";
    return { a, b };
  }

  // why the Start button is off ("" = it can start); st = { models, a, b, prompt, running }
  function whyNotStart(st) {
    if (st.running) return "cmp_why_busy";
    if ((st.models || []).length < 2) return "cmp_why_models";
    if (!st.a || !st.b) return "cmp_why_pick";
    if (st.a === st.b) return "cmp_why_same";
    if (!String(st.prompt || "").trim()) return "cmp_why_prompt";
    return "";
  }

  // the temperature field: a number from 0 to 2, 0 when it is empty or not a number (the default makes the two answers comparable)
  function clampTemp(v) {
    const n = Number(String(v == null ? "" : v).replace(",", "."));
    if (!isFinite(n)) return 0;
    return Math.min(2, Math.max(0, n));
  }

  // a time in words that need no translation: 350 ms, 4.2 s, 2 min 5 s
  function fmtMs(ms) {
    if (ms == null) return "";
    if (ms < 1000) return Math.round(ms) + " ms";
    if (ms < 60000) return (ms / 1000).toFixed(1) + " s";
    const m = Math.floor(ms / 60000), s = Math.round((ms - m * 60000) / 1000);
    return m + " min " + s + " s";
  }
  const fmtSpeed = (v) => (v == null ? "" : Number(v).toFixed(1));

  const isActive = (v) => !!v && (v.status === "running" || v.status === "restoring");

  // the lines under a model's name: [{key, vars}] in the order they are shown (a line with no number yet is left out)
  function metrics(s) {
    const out = [];
    if (s.load_ms != null) out.push({ key: "cmp_m_load", vars: { v: fmtMs(s.load_ms) } });
    if (s.first_token_ms != null) out.push({ key: "cmp_m_first", vars: { v: fmtMs(s.first_token_ms) } });
    if (s.tok_s != null) out.push({ key: "cmp_m_speed", vars: { v: fmtSpeed(s.tok_s) } });
    if (s.total_ms != null) out.push({ key: "cmp_m_total", vars: { v: fmtMs(s.total_ms) } });
    if (s.status === "done" && s.tokens > 0) out.push({ key: "cmp_m_tokens", vars: { n: s.tokens } });
    return out;
  }

  // one line that says which model wrote faster (only when both have a speed): ratio at least 1.1, else "about the same"
  function speedNote(v) {
    if (!v || v.status === "running" || v.status === "restoring") return null;
    const [a, b] = v.sides || [];
    if (!a || !b || a.tok_s == null || b.tok_s == null || a.tok_s <= 0 || b.tok_s <= 0) return null;
    const hi = Math.max(a.tok_s, b.tok_s), lo = Math.min(a.tok_s, b.tok_s);
    const x = hi / lo;
    if (x < 1.1) return { key: "cmp_similar", vars: {} };
    return { key: "cmp_faster", vars: { name: a.tok_s > b.tok_s ? a.model : b.model, x: x.toFixed(1) } };
  }

  // the one thing to announce when the state moved from `prev` to `next` (null = nothing); a poll that changed nothing never speaks
  function announceFor(prev, next) {
    if (!next) return null;
    const fresh = !prev || prev.run !== next.run;
    const cur = next.sides && next.sides[next.current];
    if (next.status === "running") {
      if (fresh) return { key: "cmp_a_start", vars: {} };
      const pc = prev.sides && prev.sides[prev.current];
      if (prev.current !== next.current || prev.status !== "running" || (pc && cur && pc.status !== cur.status)) {
        if (cur && cur.status === "loading") return { key: "cmp_a_loading", vars: { n: next.current + 1, name: cur.model } };
        if (cur && cur.status === "running") return { key: "cmp_a_asking", vars: { n: next.current + 1, name: cur.model } };
      }
      return null;
    }
    if (!fresh && prev.status === next.status) return null;
    if (next.status === "restoring") return { key: "cmp_a_restoring", vars: {} };
    if (next.status === "done") return { key: "cmp_a_done", vars: {} };
    if (next.status === "failed") return { key: "cmp_a_failed", vars: {} };
    if (next.status === "cancelled") return { key: "cmp_a_cancelled", vars: {} };
    return null;
  }

  // everything that is painted in the results: when it does not change the results are not rebuilt
  function viewSig(v) {
    if (!v) return "";
    return [v.run, v.status, v.current, v.restore, v.restore_error || "", v.loaded_before || ""].join("|") + "#" +
      (v.sides || []).map((s) => [s.status, s.text_chars, s.error || "", s.load_ms, s.first_token_ms, s.total_ms, s.tok_s, s.tokens, s.cut].join(",")).join(";");
  }

  // ============================================================================================ images tab: pure logic
  const IMG_LIMITS = { prompt_max: 4000, steps_max: 50, seed_max: 9007199254740991 };
  const imgById = (cat, id) => ((cat && cat.models) || []).find((m) => m.id === id) || null;

  // the two models the images tab starts with: the first two installed ones
  function imgDefaultPick(models) {
    const ids = (models || []).map((m) => m.id);
    return { a: ids[0] || "", b: ids.find((x) => x !== ids[0]) || "" };
  }

  // the sizes both models draw, in the order of model A; the default is the default of A when B draws it too, else the first common one (0 = none)
  function commonSizes(ma, mb) {
    if (!ma || !mb) return [];
    return (ma.sizes || []).filter((s) => (mb.sizes || []).includes(s));
  }
  function defaultSize(ma, mb) {
    const c = commonSizes(ma, mb);
    if (!c.length) return 0;
    return c.includes(ma.default_size) ? ma.default_size : c[0];
  }

  // the steps field: empty = the default of the model; else a whole number from 1 to the most the model is meant for
  function readSteps(v, model, hardMax) {
    const max = Math.min((model && model.max_steps) || hardMax || 50, hardMax || 50);
    const t = String(v == null ? "" : v).trim();
    if (!t) return { ok: true, steps: (model && model.steps) || 1, max };
    if (!/^\d{1,3}$/.test(t) || Number(t) < 1 || Number(t) > max) return { ok: false, max };
    return { ok: true, steps: Number(t), max };
  }
  // the seed field: empty = random (the server picks ONE for both pictures)
  function readSeed(v, max) {
    const t = String(v == null ? "" : v).trim();
    if (!t) return { ok: true, seed: null };
    if (!/^\d{1,16}$/.test(t) || Number(t) > (max || IMG_LIMITS.seed_max)) return { ok: false };
    return { ok: true, seed: Number(t) };
  }

  // why the Compare button of the images tab is off ("" = it can start); st = { cat, a, b, prompt, running }
  function whyNotStartImg(st) {
    if (!st.cat) return "cmp_img_why_loading";
    if (!st.cat.ready) return "cmp_img_why_not_ready";
    if (st.running) return "cmp_img_why_busy";
    if ((st.cat.models || []).length < 2) return "cmp_img_why_models";
    const ma = imgById(st.cat, st.a), mb = imgById(st.cat, st.b);
    if (!ma || !mb) return "cmp_img_why_pick";
    if (st.a === st.b) return "cmp_img_why_same";
    if (!String(st.prompt || "").trim()) return "cmp_img_why_prompt";
    if (!commonSizes(ma, mb).length) return "cmp_img_why_size";
    if ([ma, mb].some((m) => m.fit && m.fit.verdict === "no_fit" && !m.can_free)) return "cmp_img_why_ram";
    return "";
  }

  // the lines under a picture's name: time (when the picture is over), size, steps, seed
  function imgMetrics(s) {
    const out = [];
    // the load time of the model apart from the draw time, when the engine measured it
    if (s.total_ms != null && s.load_ms != null && s.draw_ms != null) out.push({ key: "cmp_img_m_load", vars: { v: fmtMs(s.load_ms) } }, { key: "cmp_img_m_draw", vars: { v: fmtMs(s.draw_ms) } });
    else if (s.total_ms != null) out.push({ key: "cmp_img_m_time", vars: { v: fmtMs(s.total_ms) } });
    if (s.size != null) out.push({ key: "cmp_img_m_size", vars: { n: s.size } });
    if (s.steps != null) out.push({ key: "cmp_img_m_steps", vars: { n: s.steps } });
    if (s.seed != null) out.push({ key: "cmp_img_m_seed", vars: { n: s.seed } });
    return out;
  }

  // one line that says which model was faster (both pictures done): ratio at least 1.1, else "about the same". Compares the draw times when
  // both sides have one (loading not counted), else the whole time (loading included)
  function imgSpeedNote(v) {
    if (!v || v.status === "running") return null;
    const [a, b] = v.sides || [];
    if (!a || !b || a.status !== "done" || b.status !== "done" || !(a.total_ms > 0) || !(b.total_ms > 0)) return null;
    const draw = a.draw_ms > 0 && b.draw_ms > 0;
    const ta = draw ? a.draw_ms : a.total_ms, tb = draw ? b.draw_ms : b.total_ms;
    const hi = Math.max(ta, tb), lo = Math.min(ta, tb);
    const x = hi / lo;
    if (x < 1.1) return { key: "cmp_img_similar", vars: {} };
    return { key: draw ? "cmp_img_faster_draw" : "cmp_img_faster", vars: { name: ta < tb ? a.name : b.name, x: x.toFixed(1) } };
  }

  // the line of a picture that is being drawn: { key, vars }
  function imgStage(s) {
    if (!s) return { key: "img_stage_text", vars: {} };
    if (s.stage === "unet") return { key: "img_stage_unet", vars: { step: Math.min((s.step || 0) + 1, s.steps || 1), steps: s.steps || 1 } };
    if (s.stage === "vae") return { key: "img_stage_vae", vars: {} };
    return { key: "img_stage_text", vars: {} };
  }

  // the one thing to announce when the state moved from prev to next (null = nothing); a poll that changed nothing never speaks
  function imgAnnounceFor(prev, next) {
    if (!next) return null;
    const fresh = !prev || prev.run !== next.run;
    const cur = next.sides && next.sides[next.current];
    if (next.status === "running") {
      if (fresh) return { key: "cmp_img_a_start", vars: {} };
      const pc = prev.sides && prev.sides[prev.current];
      if (prev.current !== next.current || (pc && cur && pc.status !== cur.status)) {
        if (cur && cur.status === "running") return { key: "cmp_img_a_drawing", vars: { n: next.current + 1, name: cur.name } };
      }
      return null;
    }
    if (!fresh && prev.status === next.status) return null;
    if (next.status === "done") return { key: "cmp_img_a_done", vars: {} };
    if (next.status === "failed") return { key: "cmp_img_a_failed", vars: {} };
    if (next.status === "cancelled") return { key: "cmp_img_a_cancelled", vars: {} };
    return null;
  }

  // what is painted in the results (the step of a picture in progress is NOT here: it is updated in place, so the cards are not rebuilt on every poll)
  function imgViewSig(v) {
    if (!v) return "";
    return [v.run, v.status, v.current, v.size, v.seed, v.decoder, !!v.chat_unloaded].join("|") + "#" +
      (v.sides || []).map((s) => [s.status, s.error || "", s.total_ms, s.png_bytes, s.steps].join(",")).join(";");
  }

  // did this poll learn that the chat model was unloaded to make room (said once per run)
  function imgUnloadedNow(prev, next) {
    return !!(next && next.chat_unloaded && !(prev && prev.run === next.run && prev.chat_unloaded));
  }

  // the name the browser gives to a saved picture
  function imgFileName(side) {
    const id = String((side && side.model) || "model").replace(/[^A-Za-z0-9._-]+/g, "-");
    return "buriti-compare-" + id + "-" + (side && side.seed != null ? side.seed : "x") + ".png";
  }

  // the tab that a key moves to (-1 = not a tab key): arrows, Home, End; no wrap, like the tabs of Models; rtl swaps the arrows
  function tabNav(key, i, n, rtl) {
    if (key === "Home") return 0;
    if (key === "End") return n - 1;
    if (key === "ArrowRight" || key === "ArrowLeft") return Math.max(0, Math.min(n - 1, i + ((key === "ArrowRight") !== !!rtl ? 1 : -1)));
    return -1;
  }

  // ============================================================================================ video tab: pure logic (A23-CMPVID-1)
  const VID_LIMITS = { prompt_max: 4000, seed_max: 9007199254740991, long_secs: 600 };

  // the sizes ("WxH") both models make, in the order of model A; the default is the default of A when B makes it too, else the first common one ("" = none)
  function vidCommonSizes(ma, mb) {
    if (!ma || !mb) return [];
    return (ma.sizes || []).filter((s) => (mb.sizes || []).includes(s));
  }
  function vidDefaultSize(ma, mb) {
    const c = vidCommonSizes(ma, mb);
    if (!c.length) return "";
    return c.includes(ma.default_size) ? ma.default_size : c[0];
  }
  // the seconds both models make: the shorter default and the shorter maximum, one decimal (rounded down)
  const secs1 = (m, frames) => (m && m.fps > 0 ? Math.floor((frames / m.fps) * 10 + 1e-6) / 10 : 0);
  function vidSeconds(ma, mb) {
    if (!ma || !mb) return { def: 0, max: 0 };
    return { def: Math.min(secs1(ma, ma.frames_default), secs1(mb, mb.frames_default)), max: Math.min(secs1(ma, ma.frames_max), secs1(mb, mb.frames_max)) };
  }
  // the seconds field: empty = the default of the pair; else a number above 0 up to the most both make (one decimal; a comma is accepted)
  function readSeconds(v, ma, mb) {
    const lim = vidSeconds(ma, mb);
    const t = String(v == null ? "" : v).trim().replace(",", ".");
    if (!t) return { ok: true, seconds: lim.def, max: lim.max };
    if (!/^\d{1,3}(\.\d)?$/.test(t) || Number(t) <= 0 || Number(t) > lim.max) return { ok: false, max: lim.max };
    return { ok: true, seconds: Number(t), max: lim.max };
  }
  const vidFrames = (m, seconds) => Math.max(1, Math.round(seconds * (m ? m.fps : 1)));

  // why the Compare button of the video tab is off ("" = it can start); st = { cat, a, b, prompt, running }
  function whyNotStartVid(st) {
    if (!st.cat) return "cmp_vid_why_loading";
    if (!st.cat.ready) return "cmp_vid_why_not_ready";
    if (st.running) return "cmp_vid_why_busy";
    if ((st.cat.models || []).length < 2) return "cmp_vid_why_models";
    const ma = imgById(st.cat, st.a), mb = imgById(st.cat, st.b);
    if (!ma || !mb) return "cmp_vid_why_pick";
    if (st.a === st.b) return "cmp_vid_why_same";
    if (!String(st.prompt || "").trim()) return "cmp_vid_why_prompt";
    if (!vidCommonSizes(ma, mb).length) return "cmp_vid_why_size";
    if ([ma, mb].some((m) => m.fit && m.fit.verdict === "no_fit")) return "cmp_vid_why_ram";
    return "";
  }

  // "about 45 s", "about 12 min", "about 2 h 10 min": the TIME verdict in words (the estimate is arithmetic, never a promise)
  function fmtEta(sec) {
    if (sec == null || !isFinite(sec) || sec < 0) return "";
    if (sec < 90) return Math.max(1, Math.round(sec)) + " s";
    const min = Math.round(sec / 60);
    if (min < 90) return min + " min";
    const h2 = Math.floor(min / 60), m2 = min % 60;
    return h2 + " h" + (m2 ? " " + m2 + " min" : "");
  }
  // the lines of the time verdict, one per model: { key, vars } (unknown = it cannot tell)
  function vidEstimateLines(est) {
    if (!est || !est.sides) return [];
    return est.sides.map((s, i) => (s.seconds == null
      ? { key: "cmp_vid_est_unknown", vars: { name: s.name } }
      : { key: "cmp_vid_est_line", vars: { name: s.name, v: fmtEta(s.seconds), n: i + 1 } }));
  }
  // the clip is expected to take more than the limit in at least one model: the person has to say yes first
  const vidNeedsConfirm = (est) => !!est && est.long === true;

  // the lines under a clip's name: time (when it is over), size, length, steps, seed
  function vidMetrics(s) {
    const out = [];
    if (s.total_ms != null) out.push({ key: "cmp_vid_m_time", vars: { v: fmtMs(s.total_ms) } });
    if (s.width != null) out.push({ key: "cmp_vid_m_size", vars: { w: s.width, h: s.height } });
    if (s.frames != null) out.push({ key: "cmp_vid_m_frames", vars: { n: s.frames, fps: s.fps } });
    if (s.steps != null) out.push({ key: "cmp_vid_m_steps", vars: { n: s.steps } });
    if (s.seed != null) out.push({ key: "cmp_vid_m_seed", vars: { n: s.seed } });
    return out;
  }
  // which model was faster (both clips done): ratio at least 1.1, else "about the same"; the time includes loading the model
  function vidSpeedNote(v) {
    if (!v || v.status === "running") return null;
    const [a, b] = v.sides || [];
    if (!a || !b || a.status !== "done" || b.status !== "done" || !(a.total_ms > 0) || !(b.total_ms > 0)) return null;
    const x = Math.max(a.total_ms, b.total_ms) / Math.min(a.total_ms, b.total_ms);
    if (x < 1.1) return { key: "cmp_vid_similar", vars: {} };
    return { key: "cmp_vid_faster", vars: { name: a.total_ms < b.total_ms ? a.name : b.name, x: x.toFixed(1) } };
  }
  // the line of a clip that is being made: { key, vars }
  function vidStage(s) {
    if (!s) return { key: "cmp_vid_stage_text", vars: {} };
    if (s.stage === "denoise") return { key: "cmp_vid_stage_denoise", vars: { step: Math.min((s.step || 0) + 1, s.steps || 1), steps: s.steps || 1 } };
    if (s.stage === "decode") return { key: "cmp_vid_stage_decode", vars: {} };
    if (s.stage === "encode") return { key: "cmp_vid_stage_encode", vars: {} };
    if (s.stage === "other") return { key: "cmp_vid_stage_other", vars: {} };
    return { key: "cmp_vid_stage_text", vars: {} };
  }
  // the one thing to announce when the state moved from prev to next (null = nothing); a poll that changed nothing never speaks
  function vidAnnounceFor(prev, next) {
    if (!next) return null;
    const fresh = !prev || prev.run !== next.run;
    const cur = next.sides && next.sides[next.current];
    if (next.status === "running") {
      if (fresh) return { key: "cmp_vid_a_start", vars: {} };
      const pc = prev.sides && prev.sides[prev.current];
      if (prev.current !== next.current || (pc && cur && pc.status !== cur.status)) {
        if (cur && cur.status === "running") return { key: "cmp_vid_a_making", vars: { n: next.current + 1, name: cur.name } };
      }
      return null;
    }
    if (!fresh && prev.status === next.status) return null;
    if (next.status === "done") return { key: "cmp_vid_a_done", vars: {} };
    if (next.status === "failed") return { key: "cmp_vid_a_failed", vars: {} };
    if (next.status === "cancelled") return { key: "cmp_vid_a_cancelled", vars: {} };
    return null;
  }
  // what is painted in the results (the step of a clip in progress is NOT here: it is updated in place)
  function vidViewSig(v) {
    if (!v) return "";
    return [v.run, v.status, v.current, v.width, v.height, v.seed, v.seconds].join("|") + "#" +
      (v.sides || []).map((s) => [s.status, s.error || "", s.total_ms, s.bytes, s.steps, s.frames, s.mime || ""].join(",")).join(";");
  }
  // the name the browser gives to a saved clip, by its type
  function vidFileName(side) {
    const id = String((side && side.model) || "model").replace(/[^A-Za-z0-9._-]+/g, "-");
    const ext = { "video/mp4": "mp4", "image/webp": "webp", "image/apng": "png" }[side && side.mime] || "bin";
    return "buriti-compare-" + id + "-" + (side && side.seed != null ? side.seed : "x") + "." + ext;
  }
  // a clip is shown with a video player unless it is an animated picture (webp, apng)
  const vidIsPlayer = (mime) => mime === "video/mp4" || mime === "video/webm";
  // the query of the estimate route for the current form (empty fields are left out so the server uses the defaults)
  function vidEstimateQuery(st) {
    const q = ["model_a=" + encodeURIComponent(st.a), "model_b=" + encodeURIComponent(st.b)];
    if (st.size) q.push("size=" + encodeURIComponent(st.size));
    if (st.seconds != null) q.push("seconds=" + encodeURIComponent(st.seconds));
    if (st.stepsA != null) q.push("steps_a=" + encodeURIComponent(st.stepsA));
    if (st.stepsB != null) q.push("steps_b=" + encodeURIComponent(st.stepsB));
    return "?" + q.join("&");
  }

  const Logic = { VID_LIMITS, vidCommonSizes, vidDefaultSize, vidSeconds, readSeconds, vidFrames, whyNotStartVid, fmtEta, vidEstimateLines, vidNeedsConfirm, vidMetrics, vidSpeedNote, vidStage, vidAnnounceFor, vidViewSig, vidFileName, vidIsPlayer, vidEstimateQuery, IMG_LIMITS, imgDefaultPick, commonSizes, defaultSize, readSteps, readSeed, whyNotStartImg, imgMetrics, imgSpeedNote, imgStage, imgAnnounceFor, imgViewSig, imgUnloadedNow, imgFileName, tabNav, DEFAULT_LIMITS, defaultPick, whyNotStart, clampTemp, fmtMs, fmtSpeed, metrics, speedNote, announceFor, viewSig, isActive };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 700;
  let LIM = DEFAULT_LIMITS;
  const S = { models: null, loaded: "", a: "", b: "", prompt: "", system: "", temp: "0", run: null, err: "", loadErr: "", sig: "", polling: 0, picked: false };
  let root = null, resultsBox = null, startBtn = null, cancelBtn = null, whyEl = null;
  let panelText = null, panelOwn = null, panelImg = null, panelVid = null, tabText = null, tabOwn = null, tabImg = null, tabVid = null, tabsEl = null;
  let TAB = "text";
  const TABS = ["text", "img", "vid", "own"]; // "own" = the own questions with the expected answer (evals.js)

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const isSession = (e) => !!e && e.name === "SessionError";
  const running = () => isActive(S.run);

  function injectCss() {
    if (document.getElementById("cmp-css")) return;
    document.head.append(h("style", { id: "cmp-css" }, `
      #cmp-screen .cmp-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:12px; }
      #cmp-screen .cmp-card h4, #cmp-screen .cmp-card h3 { margin:0 0 4px; }
      #cmp-screen .cmp-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #cmp-screen .cmp-field textarea, #cmp-screen .cmp-field input[type=text], #cmp-screen .cmp-field input[type=number], #cmp-screen .cmp-field select { width:100%; box-sizing:border-box; }
      #cmp-screen .cmp-pair { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
      #cmp-screen .cmp-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
      #cmp-screen .cmp-state { font-weight:600; }
      #cmp-screen .cmp-err { color:var(--err); overflow-wrap:anywhere; }
      #cmp-screen .cmp-metrics { list-style:none; margin:6px 0 0; padding:0; }
      #cmp-screen .cmp-metrics li { margin:2px 0; }
      #cmp-screen pre.cmp-out { white-space:pre-wrap; word-break:break-word; max-height:24rem; overflow:auto; margin:8px 0 0; padding:8px; border:1px solid var(--line); border-radius:8px; }
      #cmp-screen .cmp-note { margin:10px 0 0; }
      #cmp-screen h4.cmp-h { margin:18px 0 0; }
      /* the cards of the answers take the colour of their state (contrast of the text on each background is at least 4.5:1 in both themes; the state is also written in words) */
      #cmp-screen .cmp-side { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:8px; min-width:0; }
      #cmp-screen .cmp-side.cmp-st-done { background:#e1f2e6; border-color:#9fd0ae; }
      #cmp-screen .cmp-side.cmp-st-loading, #cmp-screen .cmp-side.cmp-st-running { background:var(--warn); border-color:var(--warn-line); }
      #cmp-screen .cmp-side.cmp-st-failed { background:#fde7e5; border-color:#e2a19b; }
      :root[data-theme="dark"] #cmp-screen .cmp-side.cmp-st-done { background:#1d3526; border-color:#2f6a46; }
      :root[data-theme="dark"] #cmp-screen .cmp-side.cmp-st-failed { background:#3b201e; border-color:#7a3a35; }
      #cmp-screen .cmp-tabs { display:flex; gap:4px; margin:8px 0 4px; border-bottom:1px solid var(--line); }
      #cmp-screen .cmp-tab { font:inherit; background:none; color:var(--muted); border:1px solid transparent; border-bottom:0; border-radius:8px 8px 0 0; padding:6px 16px; cursor:pointer; margin-bottom:-1px; }
      #cmp-screen .cmp-tab[aria-selected=true] { background:var(--card); color:var(--fg); border-color:var(--line); font-weight:600; }
      #cmp-screen img.cmp-img { display:block; max-width:100%; height:auto; margin-top:8px; border-radius:8px; border:1px solid var(--line); }
      #cmp-screen video.cmp-vid, #cmp-screen img.cmp-vid { display:block; max-width:100%; height:auto; margin-top:8px; border-radius:8px; border:1px solid var(--line); background:#000; }
      #cmp-screen .cmp-row3 { align-items:start; display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:12px; }
      @media (max-width:600px) { #cmp-screen .cmp-tab { flex:1 1 0; padding:10px 8px; } }
      @media (max-width:600px) { #cmp-screen .cmp-pair { grid-template-columns:1fr; } #cmp-screen .cmp-row .btn { flex:1 1 auto; } #cmp-screen .cmp-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function load() {
    try {
      const j = await (await api("/compare/models")).json();
      S.models = j.models || [];
      S.loaded = j.loaded || "";
      LIM = Object.assign({}, DEFAULT_LIMITS, j.limits || {});
      S.loadErr = "";
      // the pick is kept while the models it names are still installed
      if (!S.picked || !S.models.includes(S.a) || !S.models.includes(S.b)) { const d = defaultPick(S.models, S.loaded); S.a = d.a; S.b = d.b; }
    } catch (e) {
      if (isSession(e)) return;
      S.loadErr = errText(e);
    }
  }
  async function fetchRun() {
    try { return (await (await api("/compare/run")).json()).run || null; } catch (e) { return null; }
  }

  // ---------------------------------------------------------------------------------------- the form
  function render() {
    if (!root) return;
    buildShell();
    const goModels = h("button", { type: "button", class: "btn", id: "cmp-go-models" }, T("cmp_go_models"));
    goModels.onclick = () => { const b = document.getElementById("t-models"); if (b) b.click(); };
    const top = [h("h4", {}, T("cmp_title")), h("p", { class: "hint" }, T("cmp_intro")), h("p", { class: "hint" }, T("cmp_slow")), h("p", { class: "hint" }, T("cmp_chat_note"))];
    if (S.loadErr) top.push(h("p", { class: "cmp-err", role: "alert" }, S.loadErr));
    if (!S.models) { panelText.replaceChildren(h("h3", { id: "cmp-h", class: "sr" }, T("cmp_title")), h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint" }, T("cmp_loading")))); return; }
    if (S.models.length < 2) {
      panelText.replaceChildren(h("h3", { id: "cmp-h", class: "sr" }, T("cmp_title")),
        h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint", id: "cmp-few", role: "status" }, T("cmp_few")), h("div", { class: "cmp-row" }, goModels)));
      return;
    }
    const sel = (id, label, key) => {
      const s = h("select", { id }, ...S.models.map((m) => h("option", { value: m }, m + (m === S.loaded ? " (" + T("cmp_loaded_tag") + ")" : ""))));
      s.value = S[key];
      s.onchange = () => { S[key] = s.value; S.picked = true; paintActions(); };
      return h("div", { class: "cmp-field" }, h("label", { for: id }, label), s);
    };
    const prompt = h("textarea", { id: "cmp-prompt", rows: "4", maxlength: String(LIM.max_prompt), "aria-describedby": "cmp-why" });
    prompt.value = S.prompt; prompt.oninput = () => { S.prompt = prompt.value; paintActions(); };
    const system = h("textarea", { id: "cmp-system", rows: "2", maxlength: String(LIM.max_system), "aria-describedby": "cmp-system-hint" });
    system.value = S.system; system.oninput = () => { S.system = system.value; };
    const temp = h("input", { type: "number", id: "cmp-temp", min: "0", max: "2", step: "0.1", inputmode: "decimal", "aria-describedby": "cmp-temp-hint" });
    temp.value = S.temp; temp.oninput = () => { S.temp = temp.value; };
    startBtn = h("button", { type: "button", class: "btn", id: "cmp-start" }, T("cmp_start"));
    startBtn.onclick = () => startRun();
    cancelBtn = h("button", { type: "button", class: "btn sec", id: "cmp-cancel" }, T("cmp_cancel"));
    cancelBtn.onclick = () => cancelRun();
    whyEl = h("p", { class: "hint", id: "cmp-why" });
    resultsBox = h("div", { id: "cmp-results" });
    const form = h("div", { class: "cmp-card" }, ...top,
      h("div", { class: "cmp-pair", role: "group", "aria-label": T("cmp_models_aria") }, sel("cmp-a", T("cmp_model_a"), "a"), sel("cmp-b", T("cmp_model_b"), "b")),
      h("div", { class: "cmp-field" }, h("label", { for: "cmp-prompt" }, T("cmp_prompt")), prompt),
      h("div", { class: "cmp-field" }, h("label", { for: "cmp-system" }, T("cmp_system")), system, h("div", { class: "hint", id: "cmp-system-hint" }, T("cmp_system_hint"))),
      h("div", { class: "cmp-field" }, h("label", { for: "cmp-temp" }, T("cmp_temp")), temp, h("div", { class: "hint", id: "cmp-temp-hint" }, T("cmp_temp_hint"))),
      whyEl, h("div", { class: "cmp-row" }, startBtn, cancelBtn));
    panelText.replaceChildren(h("h3", { id: "cmp-h", class: "sr" }, T("cmp_title")), form, resultsBox);
    S.sig = "";
    paintActions(); paintResults();
  }

  // Start / Cancel and the fields: only while the state changes
  function paintActions() {
    if (!startBtn) return;
    const why = whyNotStart({ models: S.models, a: S.a, b: S.b, prompt: S.prompt, running: running() });
    startBtn.setAttribute("aria-disabled", why ? "true" : "false");
    cancelBtn.hidden = !running();
    if (whyEl) whyEl.textContent = why && why !== "cmp_why_busy" ? T(why) : "";
    for (const id of ["cmp-a", "cmp-b", "cmp-prompt", "cmp-system", "cmp-temp"]) { const e = document.getElementById(id); if (e) e.disabled = running(); }
  }

  // ---------------------------------------------------------------------------------------- the results
  const stateWord = (s) => T("cmp_st_" + s.status);

  function sideCard(s, i) {
    const body = [h("h4", {}, T(i === 0 ? "cmp_model_a" : "cmp_model_b") + ": ", h("span", { class: "cmp-name" }, s.model)), h("p", { class: "cmp-state" }, stateWord(s))];
    const ms = metrics(s);
    if (ms.length) body.push(h("ul", { class: "cmp-metrics" }, ...ms.map((m) => h("li", {}, T(m.key, m.vars)))));
    if (s.error) body.push(h("p", { class: "cmp-err" }, typeof tm === "function" ? tm(s.error) : s.error));
    if (s.status === "done") {
      if (!s.text) body.push(h("p", { class: "hint" }, T("cmp_empty")));
      else {
        // plain text only: textContent, never HTML
        const pre = h("pre", { class: "cmp-out", tabindex: "0", "aria-label": T("cmp_answer_aria", { name: s.model }) });
        pre.textContent = s.text;
        body.push(pre);
      }
      if (s.cut) body.push(h("p", { class: "hint" }, T("cmp_cut")));
    }
    return h("div", { class: "cmp-side cmp-st-" + s.status }, ...body);
  }

  function paintResults() {
    if (!resultsBox) return;
    const v = S.run;
    const sig = viewSig(v);
    if (sig === S.sig) return;
    S.sig = sig;
    if (!v) { resultsBox.replaceChildren(); return; }
    const kids = [h("h4", { id: "cmp-res-h", class: "cmp-h" }, T("cmp_res_h")), h("div", { class: "cmp-pair", role: "group", "aria-labelledby": "cmp-res-h" }, ...v.sides.map(sideCard))];
    const note = speedNote(v);
    if (note) kids.push(h("p", { class: "cmp-note", id: "cmp-speed-note" }, T(note.key, note.vars)));
    if (v.status === "restoring") kids.push(h("p", { class: "cmp-state cmp-note" }, T("cmp_restoring", { name: v.loaded_before || "" })));
    else if (v.status !== "running") {
      if (v.restore === "restored") kids.push(h("p", { class: "hint cmp-note", id: "cmp-restore" }, T("cmp_restore_ok", { name: v.loaded_before || "" })));
      else if (v.restore === "none") kids.push(h("p", { class: "hint cmp-note", id: "cmp-restore" }, T("cmp_restore_none")));
      else if (v.restore === "failed") kids.push(h("p", { class: "cmp-err cmp-note", id: "cmp-restore", role: "alert" }, T("cmp_restore_failed", { name: v.loaded_before || "", why: typeof tm === "function" ? tm(v.restore_error || "") : v.restore_error || "" })));
    }
    resultsBox.replaceChildren(...kids);
  }

  function setRun(run) {
    const prev = S.run;
    S.run = run;
    const say = announceFor(prev, run);
    if (say) announce(T(say.key, say.vars));
    paintActions(); paintResults();
    if (running()) poll();
  }

  function poll() {
    if (S.polling) return;
    S.polling = setTimeout(async function tick() {
      S.polling = 0;
      if (!running()) return;
      const run = await fetchRun();
      if (run) setRun(run);
      if (running() && !S.polling) S.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  // the results grow below the form: after the click the page goes down to them (smooth, unless the person asked for less motion), so nobody has to guess that the screen grew
  function scrollToResults(el) {
    if (!el || !el.scrollIntoView) return;
    const calm = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
    try { el.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" }); } catch (e) { el.scrollIntoView(); }
  }

  async function startRun() {
    const why = whyNotStart({ models: S.models, a: S.a, b: S.b, prompt: S.prompt, running: running() });
    if (why) { announce(T(why)); return; }
    S.err = "";
    try {
      const j = await (await post("/compare/run", { model_a: S.a, model_b: S.b, prompt: S.prompt, system: S.system, temperature: clampTemp(S.temp) })).json();
      S.sig = ""; setRun(j.run);
      scrollToResults(resultsBox);
    } catch (e) { if (!isSession(e)) { S.err = errText(e); announce(S.err); showErr(); } }
  }
  function showErr() {
    if (!resultsBox) return;
    resultsBox.replaceChildren(h("p", { class: "cmp-err", role: "alert", id: "cmp-start-err" }, S.err));
    S.sig = "";
  }

  async function cancelRun() {
    try {
      const j = await (await post("/compare/run/cancel", {})).json();
      if (j.run) setRun(j.run);
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  // ---------------------------------------------------------------------------------------- the two tabs
  function buildShell() {
    injectCss();
    if (tabsEl) return;
    const mk = (id) => h("button", { type: "button", role: "tab", class: "cmp-tab", id: "cmp-tab-" + id, "aria-controls": "cmp-panel-" + id, "aria-selected": "false", tabindex: "-1" });
    tabText = mk("text"); tabOwn = mk("own"); tabImg = mk("img"); tabVid = mk("vid");
    tabText.onclick = () => setTab("text", false);
    tabOwn.onclick = () => setTab("own", false);
    tabImg.onclick = () => setTab("img", false);
    tabVid.onclick = () => setTab("vid", false);
    tabsEl = h("div", { class: "cmp-tabs", role: "tablist", id: "cmp-tablist" }, tabText, tabImg, tabVid, tabOwn);
    tabsEl.addEventListener("keydown", (ev) => {
      const j = tabNav(ev.key, TABS.indexOf(TAB), TABS.length, document.documentElement.dir === "rtl");
      if (j < 0) return;
      ev.preventDefault();
      setTab(TABS[j], true);
    });
    panelText = h("div", { id: "cmp-panel-text", role: "tabpanel", "aria-labelledby": "cmp-tab-text" });
    panelOwn = h("div", { id: "cmp-panel-own", role: "tabpanel", "aria-labelledby": "cmp-tab-own", hidden: "" });
    panelImg = h("div", { id: "cmp-panel-img", role: "tabpanel", "aria-labelledby": "cmp-tab-img", hidden: "" });
    panelVid = h("div", { id: "cmp-panel-vid", role: "tabpanel", "aria-labelledby": "cmp-tab-vid", hidden: "" });
    root.replaceChildren(tabsEl, panelText, panelImg, panelVid, panelOwn);
    paintTabs();
  }
  function paintTabs() {
    tabText.textContent = T("cmp_tab_text");
    tabOwn.textContent = T("cmp_tab_own");
    tabImg.textContent = T("cmp_tab_img");
    tabsEl.setAttribute("aria-label", T("cmp_tabs_aria"));
    tabVid.textContent = T("cmp_tab_vid");
    const img = TAB === "img", vid = TAB === "vid";
    for (const [b, sel] of [[tabText, TAB === "text"], [tabOwn, TAB === "own"], [tabImg, img], [tabVid, vid]]) { b.setAttribute("aria-selected", String(sel)); b.setAttribute("tabindex", sel ? "0" : "-1"); }
    panelText.hidden = TAB !== "text";
    panelOwn.hidden = TAB !== "own";
    panelImg.hidden = !img;
    panelVid.hidden = !vid;
  }
  function setTab(name, focus) {
    if (name !== TAB) {
      TAB = name;
      paintTabs();
      if (name === "own") window.evalsOpen(panelOwn);
      if (name === "img") activateImg();
      if (name === "vid") activateVid();
    }
    if (focus) ({ text: tabText, own: tabOwn, img: tabImg, vid: tabVid })[name].focus();
  }

  // ---------------------------------------------------------------------------------------- the images tab: state
  const I = { cat: null, a: "", b: "", prompt: "", size: 0, stepsA: "", stepsB: "", dirtyA: false, dirtyB: false, seed: "", decoder: "fast", run: null, err: "", loadErr: "", sig: "", polling: 0,
    picked: false, notice: false, urls: [null, null], urlRun: 0, fetching: [false, false] };
  let iRes = null, iStart = null, iCancel = null, iWhy = null, iErr = null, iNoticeBox = null, iSize = null, iStepsA = null, iStepsB = null, iLabA = null, iLabB = null, iDec = null, iDecWrap = null;
  const imgRunning = () => isActive(I.run);
  const mA = () => imgById(I.cat, I.a);
  const mB = () => imgById(I.cat, I.b);
  const imgLim = () => Object.assign({}, IMG_LIMITS, (I.cat && I.cat.limits) || {});

  async function loadImg() {
    try {
      const j = await (await api("/compare/images/models")).json();
      I.cat = j;
      I.loadErr = "";
      const ids = (j.models || []).map((m) => m.id);
      if (!I.picked || !ids.includes(I.a) || !ids.includes(I.b)) { const d = imgDefaultPick(j.models); I.a = d.a; I.b = d.b; I.dirtyA = false; I.dirtyB = false; }
      syncImgFields();
    } catch (e) {
      if (isSession(e)) return;
      I.loadErr = errText(e);
    }
  }
  async function fetchImgRun() {
    try { return (await (await api("/compare/images/run")).json()).run || null; } catch (e) { return null; }
  }
  // the size stays while both models still draw it; a steps field the person did not touch follows its model
  function syncImgFields() {
    const a = mA(), b = mB();
    if (!commonSizes(a, b).includes(Number(I.size))) I.size = defaultSize(a, b);
    if (a && !I.dirtyA) I.stepsA = String(a.steps);
    if (b && !I.dirtyB) I.stepsB = String(b.steps);
  }

  // ---------------------------------------------------------------------------------------- the images tab: the form
  function renderImg() {
    buildShell();
    const head = h("h3", { id: "cmp-img-h", class: "sr" }, T("cmp_img_title"));
    const goModels = h("button", { type: "button", class: "btn", id: "cmp-img-go-models" }, T("cmp_go_models"));
    goModels.onclick = () => { const b = document.getElementById("t-models"); if (b) b.click(); const m = document.getElementById("mt-img"); if (m) m.click(); };
    const top = [h("h4", {}, T("cmp_img_title")), h("p", { class: "hint" }, T("cmp_img_intro")), h("p", { class: "hint" }, T("cmp_img_slow")), h("p", { class: "hint" }, T("cmp_img_memory"))];
    if (I.loadErr) top.push(h("p", { class: "cmp-err", role: "alert" }, I.loadErr));
    if (!I.cat) { panelImg.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint" }, T("cmp_loading")))); return; }
    if (!I.cat.ready) { panelImg.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint", id: "cmp-img-notready", role: "status" }, T("cmp_img_why_not_ready")))); return; }
    if ((I.cat.models || []).length < 2) {
      panelImg.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint", id: "cmp-img-few", role: "status" }, T("cmp_img_few")), h("div", { class: "cmp-row" }, goModels)));
      return;
    }
    const lim = imgLim();
    const sel = (id, label, key) => {
      const s = h("select", { id }, ...I.cat.models.map((m) => h("option", { value: m.id }, m.experimental ? T("img_experimental_opt", { name: m.name }) : m.name)));
      s.value = I[key];
      s.onchange = () => {
        I[key] = s.value; I.picked = true;
        if (key === "a") I.dirtyA = false; else I.dirtyB = false;
        syncImgFields(); paintImgFields(); paintImgActions();
      };
      return h("div", { class: "cmp-field" }, h("label", { for: id }, label), s);
    };
    const prompt = h("textarea", { id: "cmp-img-prompt", rows: "3", maxlength: String(lim.prompt_max), autocomplete: "off", spellcheck: "true", "aria-describedby": "cmp-img-why", placeholder: T("img_prompt_ph") });
    prompt.value = I.prompt; prompt.oninput = () => { I.prompt = prompt.value; paintImgActions(); };
    iSize = h("select", { id: "cmp-img-size", "aria-describedby": "cmp-img-size-hint" });
    iSize.onchange = () => { I.size = Number(iSize.value); };
    iStepsA = h("input", { type: "text", id: "cmp-img-steps-a", inputmode: "numeric", autocomplete: "off", "aria-describedby": "cmp-img-steps-hint" });
    iStepsA.oninput = () => { I.stepsA = iStepsA.value; I.dirtyA = true; };
    iStepsB = h("input", { type: "text", id: "cmp-img-steps-b", inputmode: "numeric", autocomplete: "off", "aria-describedby": "cmp-img-steps-hint" });
    iStepsB.oninput = () => { I.stepsB = iStepsB.value; I.dirtyB = true; };
    iLabA = h("label", { for: "cmp-img-steps-a" }, "");
    iLabB = h("label", { for: "cmp-img-steps-b" }, "");
    const seed = h("input", { type: "text", id: "cmp-img-seed", inputmode: "numeric", autocomplete: "off", spellcheck: "false", "aria-describedby": "cmp-img-seed-hint" });
    seed.value = I.seed; seed.oninput = () => { I.seed = seed.value; };
    iDec = h("select", { id: "cmp-img-decoder", "aria-describedby": "cmp-img-decoder-hint" }, h("option", { value: "fast" }, T("img_decoder_fast")), h("option", { value: "full" }, T("img_decoder_full")));
    iDec.value = I.decoder; iDec.onchange = () => { I.decoder = iDec.value; };
    iDecWrap = h("div", { class: "cmp-field", id: "cmp-img-decoder-wrap" }, h("label", { for: "cmp-img-decoder" }, T("img_decoder_label")), iDec, h("div", { class: "hint", id: "cmp-img-decoder-hint" }, T("img_decoder_hint")));
    // the acceptable-use notice of Create image: shown once per device before the first picture, never a window that traps the keyboard
    const ok = h("button", { type: "button", class: "btn", id: "cmp-img-notice-ok" }, T("img_notice_ok"));
    ok.onclick = () => ackImgNotice();
    iNoticeBox = h("div", { class: "card warn", id: "cmp-img-notice", role: "group", "aria-labelledby": "cmp-img-notice-h", hidden: "" },
      h("strong", { id: "cmp-img-notice-h" }, T("img_notice_title")), h("p", { style: "margin:6px 0 0" }, T("img_notice_text")), h("div", { class: "cmp-row" }, ok));
    iNoticeBox.hidden = !I.notice;
    iStart = h("button", { type: "button", class: "btn", id: "cmp-img-start", "aria-describedby": "cmp-img-why" }, T("cmp_img_start"));
    iStart.onclick = () => startImg();
    iCancel = h("button", { type: "button", class: "btn sec", id: "cmp-img-cancel" }, T("cmp_cancel"));
    iCancel.onclick = () => cancelImg();
    iWhy = h("p", { class: "hint", id: "cmp-img-why" });
    iErr = h("p", { class: "cmp-err", id: "cmp-img-err", role: "alert", hidden: "" });
    iRes = h("div", { id: "cmp-img-results" });
    const form = h("div", { class: "cmp-card" }, ...top,
      h("div", { class: "cmp-pair", role: "group", "aria-label": T("cmp_models_aria") }, sel("cmp-img-a", T("cmp_model_a"), "a"), sel("cmp-img-b", T("cmp_model_b"), "b")),
      h("div", { class: "cmp-field" }, h("label", { for: "cmp-img-prompt" }, T("cmp_img_prompt")), prompt),
      h("div", { class: "cmp-row3" },
        h("div", { class: "cmp-field" }, h("label", { for: "cmp-img-size" }, T("img_size_label")), iSize, h("div", { class: "hint", id: "cmp-img-size-hint" }, T("cmp_img_size_hint"))),
        h("div", { class: "cmp-field" }, iLabA, iStepsA),
        h("div", { class: "cmp-field" }, iLabB, iStepsB),
        h("div", { class: "cmp-field" }, h("label", { for: "cmp-img-seed" }, T("img_seed")), seed, h("div", { class: "hint", id: "cmp-img-seed-hint" }, T("cmp_img_seed_hint")))),
      h("div", { class: "hint", id: "cmp-img-steps-hint" }, T("img_steps_hint")),
      iDecWrap, iNoticeBox, iWhy, iErr, h("div", { class: "cmp-row" }, iStart, iCancel));
    panelImg.replaceChildren(head, form, iRes);
    I.sig = "";
    paintImgFields(); paintImgActions(); paintImgResults(true);
  }

  // the parts of the form that follow the two models (size list, steps labels and values, decoder choice)
  function paintImgFields() {
    if (!iSize) return;
    const a = mA(), b = mB();
    const sizes = commonSizes(a, b);
    iSize.replaceChildren(...sizes.map((n) => h("option", { value: String(n) }, T("img_size_opt", { n }))));
    iSize.value = String(I.size);
    iLabA.textContent = T("cmp_img_steps_for", { name: T("cmp_model_a") }); // short on purpose: the model names are long and broke the label in two lines
    iLabB.textContent = T("cmp_img_steps_for", { name: T("cmp_model_b") });
    iStepsA.value = I.stepsA; iStepsB.value = I.stepsB;
    iDecWrap.hidden = !((a && a.fast_decoder) || (b && b.fast_decoder));
  }

  function imgStartWhy() {
    return whyNotStartImg({ cat: I.cat, a: I.a, b: I.b, prompt: I.prompt, running: imgRunning() });
  }
  function paintImgActions() {
    if (!iStart) return;
    const why = imgStartWhy();
    iStart.setAttribute("aria-disabled", why ? "true" : "false");
    iCancel.hidden = !imgRunning();
    iWhy.textContent = why && why !== "cmp_img_why_busy" ? T(why) : "";
    for (const id of ["cmp-img-a", "cmp-img-b", "cmp-img-prompt", "cmp-img-size", "cmp-img-steps-a", "cmp-img-steps-b", "cmp-img-seed", "cmp-img-decoder"]) { const e = document.getElementById(id); if (e) e.disabled = imgRunning(); }
  }
  function showImgErr(msg) {
    I.err = msg || "";
    if (!iErr) return;
    iErr.textContent = I.err;
    iErr.hidden = !I.err;
    if (I.err) announce(I.err);
  }

  async function ackImgNotice() {
    try { await post("/imagegen/notice", {}); } catch (e) { if (!isSession(e)) showImgErr(errText(e)); return; }
    if (I.cat) I.cat.notice_ack = true;
    I.notice = false;
    if (iNoticeBox) iNoticeBox.hidden = true;
    announce(T("img_notice_done"));
    if (iStart && iStart.focus) iStart.focus();
    startImg(); // the person clicked Compare before: "Understood" goes on with it, no second click (owner, 2026-12-18)
  }
  function showImgNotice() {
    I.notice = true;
    if (iNoticeBox) iNoticeBox.hidden = false;
    announce(T("img_notice_title") + ". " + T("img_notice_text"));
    const ok = document.getElementById("cmp-img-notice-ok");
    if (ok && ok.focus) ok.focus();
  }

  // ---------------------------------------------------------------------------------------- the images tab: results
  const imgStateWord = (s) => (s.status === "running" ? T("cmp_img_st_running") : T("cmp_st_" + s.status));

  function savePicture(i) {
    const s = I.run && I.run.sides[i];
    if (!s || !I.urls[i]) return;
    const a = h("a", { href: I.urls[i], download: imgFileName(s), style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    announce(T("img_saved"));
  }

  function imgSideCard(s, i) {
    const body = [h("h4", {}, T(i === 0 ? "cmp_model_a" : "cmp_model_b") + ": ", h("span", { class: "cmp-name" }, s.name)), h("p", { class: "cmp-state" }, imgStateWord(s))];
    if (s.status === "running") body.push(h("p", { class: "hint", id: "cmp-img-prog-" + i }, ""));
    const ms = imgMetrics(s);
    if (ms.length) body.push(h("ul", { class: "cmp-metrics" }, ...ms.map((m) => h("li", {}, T(m.key, m.vars)))));
    if (s.error) body.push(h("p", { class: "cmp-err" }, typeof tm === "function" ? tm(s.error) : s.error));
    if (s.status === "done") {
      if (I.urls[i]) {
        const save = h("button", { type: "button", class: "btn sec", id: "cmp-img-save-" + i, "aria-label": T("cmp_img_save_for", { name: s.name }) }, T("img_save"));
        save.onclick = () => savePicture(i);
        body.push(h("img", { class: "cmp-img", src: I.urls[i], alt: T("cmp_img_alt", { name: s.name }) }), h("div", { class: "cmp-row" }, save));
      } else body.push(h("p", { class: "hint" }, T("cmp_img_pic_loading")));
    }
    return h("div", { class: "cmp-side cmp-st-" + s.status }, ...body);
  }

  function paintImgResults(force) {
    if (!iRes) return;
    const v = I.run;
    const sig = imgViewSig(v) + "|" + I.urls.map((u) => (u ? 1 : 0)).join("");
    if (!force && sig === I.sig) return;
    I.sig = sig;
    if (!v) { iRes.replaceChildren(); return; }
    const kids = [h("h4", { id: "cmp-img-res-h", class: "cmp-h" }, T("cmp_img_res_h")), h("div", { class: "cmp-pair", role: "group", "aria-labelledby": "cmp-img-res-h" }, ...v.sides.map(imgSideCard))];
    kids.push(h("p", { class: "hint cmp-note", id: "cmp-img-note" }, T("cmp_img_note", { size: v.size, seed: v.seed, decoder: T(v.decoder === "full" ? "cmp_img_dec_full" : "cmp_img_dec_fast") })));
    if (v.chat_unloaded) kids.splice(1, 0, h("p", { class: "cmp-note", id: "cmp-img-unloaded" }, T("cmp_img_unloaded")));
    const note = imgSpeedNote(v);
    if (note) kids.push(h("p", { class: "cmp-note", id: "cmp-img-speed-note" }, T(note.key, note.vars)));
    if (v.status !== "running") {
      const again = h("button", { type: "button", class: "btn sec", id: "cmp-img-use-seed" }, T("cmp_img_use_seed"));
      again.onclick = () => { I.seed = String(v.seed); const e = document.getElementById("cmp-img-seed"); if (e) { e.value = I.seed; e.focus(); } announce(T("cmp_img_seed_set", { seed: v.seed })); };
      kids.push(h("div", { class: "cmp-row" }, again));
    }
    iRes.replaceChildren(...kids);
    paintImgProgress();
  }
  // the step of the picture that is being drawn, written in place (the cards are not rebuilt on every poll)
  function paintImgProgress() {
    const v = I.run;
    if (!v) return;
    v.sides.forEach((s, i) => {
      const el = document.getElementById("cmp-img-prog-" + i);
      if (!el || s.status !== "running") return;
      const st = imgStage(s), txt = T(st.key, st.vars);
      if (el.textContent !== txt) el.textContent = txt;
    });
  }

  function revokePics() {
    for (const u of I.urls) if (u) { try { URL.revokeObjectURL(u); } catch (e) { /* ignore */ } }
    I.urls = [null, null]; I.fetching = [false, false];
  }
  // the pictures are fetched once each, when its side is done; they live in the page (blob URLs) until the next comparison
  function fetchPics() {
    const v = I.run;
    if (!v) return;
    if (I.urlRun !== v.run) { revokePics(); I.urlRun = v.run; }
    v.sides.forEach((s, i) => {
      if (s.status !== "done" || I.urls[i] || I.fetching[i]) return;
      I.fetching[i] = true;
      const run = v.run;
      api("/compare/images/picture?side=" + i).then((r) => r.blob()).then((b) => {
        if (I.urlRun !== run) return;
        I.urls[i] = URL.createObjectURL(b);
        I.fetching[i] = false;
        paintImgResults(true);
      }).catch(() => { I.fetching[i] = false; });
    });
  }

  function setImgRun(run) {
    const prev = I.run;
    I.run = run;
    const say = imgAnnounceFor(prev, run);
    // one announcement, so the second text does not replace the first
    const lines = [say ? T(say.key, say.vars) : "", imgUnloadedNow(prev, run) ? T("cmp_img_unloaded") : ""].filter(Boolean);
    if (lines.length) announce(lines.join(" "));
    fetchPics();
    paintImgActions(); paintImgResults(false); paintImgProgress();
    if (imgRunning()) pollImg();
  }
  function pollImg() {
    if (I.polling) return;
    I.polling = setTimeout(async function tick() {
      I.polling = 0;
      if (!imgRunning()) return;
      const run = await fetchImgRun();
      if (run) setImgRun(run);
      if (imgRunning() && !I.polling) I.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function startImg() {
    const why = imgStartWhy();
    if (why) { announce(T(why)); return; }
    if (!I.cat.notice_ack) { showImgNotice(); return; }
    const a = mA(), b = mB(), lim = imgLim();
    const sa = readSteps(I.stepsA, a, lim.steps_max), sb = readSteps(I.stepsB, b, lim.steps_max);
    if (!sa.ok) { showImgErr(T("cmp_img_err_steps", { name: a.name, max: sa.max })); return; }
    if (!sb.ok) { showImgErr(T("cmp_img_err_steps", { name: b.name, max: sb.max })); return; }
    const sd = readSeed(I.seed, lim.seed_max);
    if (!sd.ok) { showImgErr(T("img_err_seed")); return; }
    showImgErr("");
    const body = { model_a: I.a, model_b: I.b, prompt: I.prompt.trim(), size: Number(I.size), steps_a: sa.steps, steps_b: sb.steps };
    if (sd.seed != null) body.seed = sd.seed;
    if (I.decoder === "full" && ((a && a.fast_decoder) || (b && b.fast_decoder))) body.decoder = "full";
    try {
      const j = await (await post("/compare/images/run", body)).json();
      I.sig = "";
      setImgRun(j.run);
      scrollToResults(iRes);
    } catch (e) {
      if (isSession(e)) return;
      // the notice was not read on this device after all (another browser, a reset): show it
      if (e && /err_cmp_img_notice/.test(String(e.message))) { if (I.cat) I.cat.notice_ack = false; showImgNotice(); return; }
      showImgErr(errText(e));
    }
  }
  async function cancelImg() {
    try {
      const j = await (await post("/compare/images/run/cancel", {})).json();
      if (j.run) setImgRun(j.run);
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  async function activateImg() {
    if (!root) return;
    buildShell();
    if (!I.cat) renderImg();
    await loadImg();
    const run = await fetchImgRun();
    if (run) { I.run = run; fetchPics(); }
    renderImg();
    if (imgRunning()) pollImg();
  }

  // ---------------------------------------------------------------------------------------- the video tab: state
  const V = { cat: null, a: "", b: "", prompt: "", size: "", seconds: "", secDirty: false, stepsA: "", stepsB: "", dirtyA: false, dirtyB: false, seed: "", run: null, err: "", loadErr: "", sig: "", polling: 0,
    picked: false, notice: false, urls: [null, null], kinds: [null, null], urlRun: 0, fetching: [false, false], est: null, estSeq: 0, estTimer: 0, confirm: false };
  let vRes = null, vStart = null, vCancel = null, vWhy = null, vErr = null, vNoticeBox = null, vSize = null, vSeconds = null, vStepsA = null, vStepsB = null, vLabA = null, vLabB = null, vEstBox = null, vConfirmBox = null, vConfirmOk = null;
  const vidRunning = () => isActive(V.run);
  const vA = () => imgById(V.cat, V.a);
  const vB = () => imgById(V.cat, V.b);
  const vidLim = () => Object.assign({}, VID_LIMITS, (V.cat && V.cat.limits) || {});

  async function loadVid() {
    try {
      const j = await (await api("/compare/video/models")).json();
      V.cat = j;
      V.loadErr = "";
      const ids = (j.models || []).map((m) => m.id);
      if (!V.picked || !ids.includes(V.a) || !ids.includes(V.b)) { const d = imgDefaultPick(j.models); V.a = d.a; V.b = d.b; V.dirtyA = false; V.dirtyB = false; V.secDirty = false; }
      syncVidFields();
    } catch (e) {
      if (isSession(e)) return;
      V.loadErr = errText(e);
    }
  }
  async function fetchVidRun() {
    try { return (await (await api("/compare/video/job")).json()).run || null; } catch (e) { return null; }
  }
  // the size stays while both models still make it; the length and the steps the person did not touch follow the models
  function syncVidFields() {
    const a = vA(), b = vB();
    if (!vidCommonSizes(a, b).includes(V.size)) V.size = vidDefaultSize(a, b);
    if (a && b && !V.secDirty) { const s = vidSeconds(a, b); V.seconds = s.def ? String(s.def) : ""; }
    if (a && !V.dirtyA) V.stepsA = String(a.steps);
    if (b && !V.dirtyB) V.stepsB = String(b.steps);
  }

  // ---------------------------------------------------------------------------------------- the video tab: the form
  function renderVid() {
    buildShell();
    const head = h("h3", { id: "cmp-vid-h", class: "sr" }, T("cmp_vid_title"));
    const goModels = h("button", { type: "button", class: "btn", id: "cmp-vid-go-models" }, T("cmp_go_models"));
    goModels.onclick = () => { const b = document.getElementById("t-models"); if (b) b.click(); const m = document.getElementById("mt-vid"); if (m) m.click(); };
    const top = [h("h4", {}, T("cmp_vid_title")), h("p", { class: "hint" }, T("cmp_vid_intro")), h("p", { class: "hint" }, T("cmp_vid_slow")), h("p", { class: "hint" }, T("cmp_vid_memory"))];
    if (V.loadErr) top.push(h("p", { class: "cmp-err", role: "alert" }, V.loadErr));
    if (!V.cat) { panelVid.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint" }, T("cmp_loading")))); return; }
    if (!V.cat.ready) { panelVid.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint", id: "cmp-vid-notready", role: "status" }, T("cmp_vid_why_not_ready")))); return; }
    // fewer than two installed video models: the attention card of the images tab, with the way to Models
    if ((V.cat.models || []).length < 2) {
      panelVid.replaceChildren(head, h("div", { class: "cmp-card" }, ...top, h("p", { class: "hint", id: "cmp-vid-few", role: "status" }, T("cmp_vid_few")), h("div", { class: "cmp-row" }, goModels)));
      return;
    }
    const lim = vidLim();
    const sel = (id, label, key) => {
      const s = h("select", { id }, ...V.cat.models.map((m) => h("option", { value: m.id }, m.experimental ? T("img_experimental_opt", { name: m.name }) : m.name)));
      s.value = V[key];
      s.onchange = () => {
        V[key] = s.value; V.picked = true;
        if (key === "a") V.dirtyA = false; else V.dirtyB = false;
        V.secDirty = false; V.confirm = false;
        syncVidFields(); paintVidFields(); paintVidActions(); scheduleEstimate();
      };
      return h("div", { class: "cmp-field" }, h("label", { for: id }, label), s);
    };
    const prompt = h("textarea", { id: "cmp-vid-prompt", rows: "3", maxlength: String(lim.prompt_max), autocomplete: "off", spellcheck: "true", "aria-describedby": "cmp-vid-why", placeholder: T("cmp_vid_prompt_ph") });
    prompt.value = V.prompt; prompt.oninput = () => { V.prompt = prompt.value; paintVidActions(); };
    vSize = h("select", { id: "cmp-vid-size", "aria-describedby": "cmp-vid-size-hint" });
    vSize.onchange = () => { V.size = vSize.value; V.confirm = false; scheduleEstimate(); };
    vSeconds = h("input", { type: "text", id: "cmp-vid-seconds", inputmode: "decimal", autocomplete: "off", "aria-describedby": "cmp-vid-seconds-hint" });
    vSeconds.oninput = () => { V.seconds = vSeconds.value; V.secDirty = true; V.confirm = false; scheduleEstimate(); };
    vStepsA = h("input", { type: "text", id: "cmp-vid-steps-a", inputmode: "numeric", autocomplete: "off", "aria-describedby": "cmp-vid-steps-hint" });
    vStepsA.oninput = () => { V.stepsA = vStepsA.value; V.dirtyA = true; V.confirm = false; scheduleEstimate(); };
    vStepsB = h("input", { type: "text", id: "cmp-vid-steps-b", inputmode: "numeric", autocomplete: "off", "aria-describedby": "cmp-vid-steps-hint" });
    vStepsB.oninput = () => { V.stepsB = vStepsB.value; V.dirtyB = true; V.confirm = false; scheduleEstimate(); };
    vLabA = h("label", { for: "cmp-vid-steps-a" }, "");
    vLabB = h("label", { for: "cmp-vid-steps-b" }, "");
    const seed = h("input", { type: "text", id: "cmp-vid-seed", inputmode: "numeric", autocomplete: "off", spellcheck: "false", "aria-describedby": "cmp-vid-seed-hint" });
    seed.value = V.seed; seed.oninput = () => { V.seed = seed.value; };
    // the acceptable-use notice of Create video: shown once per device before the first clip, never a window that traps the keyboard
    const ok = h("button", { type: "button", class: "btn", id: "cmp-vid-notice-ok" }, T("cmp_vid_notice_ok"));
    ok.onclick = () => ackVidNotice();
    vNoticeBox = h("div", { class: "card warn", id: "cmp-vid-notice", role: "group", "aria-labelledby": "cmp-vid-notice-h", hidden: "" },
      h("strong", { id: "cmp-vid-notice-h" }, T("cmp_vid_notice_title")), h("p", { style: "margin:6px 0 0" }, T("cmp_vid_notice_text")), h("div", { class: "cmp-row" }, ok));
    vNoticeBox.hidden = !V.notice;
    // the time verdict (always visible, refreshed when the form changes) and the question for a run that is expected to take long
    vEstBox = h("div", { class: "cmp-note", id: "cmp-vid-est" });
    vConfirmOk = h("button", { type: "button", class: "btn", id: "cmp-vid-confirm-ok" }, T("cmp_vid_confirm_ok"));
    vConfirmOk.onclick = () => startVid(true);
    vConfirmBox = h("div", { class: "card warn", id: "cmp-vid-confirm", role: "group", "aria-labelledby": "cmp-vid-confirm-h", hidden: "" });
    vStart = h("button", { type: "button", class: "btn", id: "cmp-vid-start", "aria-describedby": "cmp-vid-why" }, T("cmp_vid_start"));
    vStart.onclick = () => startVid(false);
    vCancel = h("button", { type: "button", class: "btn sec", id: "cmp-vid-cancel" }, T("cmp_cancel"));
    vCancel.onclick = () => cancelVid();
    vWhy = h("p", { class: "hint", id: "cmp-vid-why" });
    vErr = h("p", { class: "cmp-err", id: "cmp-vid-err", role: "alert", hidden: "" });
    vRes = h("div", { id: "cmp-vid-results" });
    const form = h("div", { class: "cmp-card" }, ...top,
      h("div", { class: "cmp-pair", role: "group", "aria-label": T("cmp_models_aria") }, sel("cmp-vid-a", T("cmp_model_a"), "a"), sel("cmp-vid-b", T("cmp_model_b"), "b")),
      h("div", { class: "cmp-field" }, h("label", { for: "cmp-vid-prompt" }, T("cmp_vid_prompt")), prompt),
      h("div", { class: "cmp-row3" },
        h("div", { class: "cmp-field" }, h("label", { for: "cmp-vid-size" }, T("cmp_vid_size")), vSize, h("div", { class: "hint", id: "cmp-vid-size-hint" }, T("cmp_vid_size_hint"))),
        h("div", { class: "cmp-field" }, h("label", { for: "cmp-vid-seconds" }, T("cmp_vid_seconds")), vSeconds, h("div", { class: "hint", id: "cmp-vid-seconds-hint" }, "")),
        h("div", { class: "cmp-field" }, vLabA, vStepsA),
        h("div", { class: "cmp-field" }, vLabB, vStepsB),
        h("div", { class: "cmp-field" }, h("label", { for: "cmp-vid-seed" }, T("cmp_vid_seed")), seed, h("div", { class: "hint", id: "cmp-vid-seed-hint" }, T("cmp_vid_seed_hint")))),
      h("div", { class: "hint", id: "cmp-vid-steps-hint" }, T("cmp_vid_steps_hint")),
      vEstBox, vConfirmBox, vNoticeBox, vWhy, vErr, h("div", { class: "cmp-row" }, vStart, vCancel));
    panelVid.replaceChildren(head, form, vRes);
    V.sig = "";
    paintVidFields(); paintVidActions(); paintVidResults(true); paintEstimate();
    scheduleEstimate();
  }

  // the parts of the form that follow the two models (size list, seconds hint, steps labels and values)
  function paintVidFields() {
    if (!vSize) return;
    const a = vA(), b = vB();
    vSize.replaceChildren(...vidCommonSizes(a, b).map((s) => h("option", { value: s }, s.replace("x", " \u00d7 "))));
    vSize.value = V.size;
    vSeconds.value = V.seconds;
    const lim = vidSeconds(a, b);
    const hint = document.getElementById("cmp-vid-seconds-hint");
    if (hint) hint.textContent = lim.max ? T("cmp_vid_seconds_hint", { max: lim.max }) : "";
    vLabA.textContent = T("cmp_vid_steps_for", { name: T("cmp_model_a") });
    vLabB.textContent = T("cmp_vid_steps_for", { name: T("cmp_model_b") });
    vStepsA.value = V.stepsA; vStepsB.value = V.stepsB;
  }

  function vidStartWhy() {
    return whyNotStartVid({ cat: V.cat, a: V.a, b: V.b, prompt: V.prompt, running: vidRunning() });
  }
  function paintVidActions() {
    if (!vStart) return;
    const why = vidStartWhy();
    vStart.setAttribute("aria-disabled", why ? "true" : "false");
    vCancel.hidden = !vidRunning();
    vWhy.textContent = why && why !== "cmp_vid_why_busy" ? T(why) : "";
    for (const id of ["cmp-vid-a", "cmp-vid-b", "cmp-vid-prompt", "cmp-vid-size", "cmp-vid-seconds", "cmp-vid-steps-a", "cmp-vid-steps-b", "cmp-vid-seed"]) { const e = document.getElementById(id); if (e) e.disabled = vidRunning(); }
  }
  function showVidErr(msg) {
    V.err = msg || "";
    if (!vErr) return;
    vErr.textContent = V.err;
    vErr.hidden = !V.err;
    if (V.err) announce(V.err);
  }

  // ---------------------------------------------------------------------------------------- the video tab: the time verdict
  // the numbers of the form as the estimate route and the start take them (null = a field that is not valid yet)
  function vidForm() {
    const a = vA(), b = vB();
    if (!a || !b) return null;
    const lim = vidLim();
    const sa = readSteps(V.stepsA, a, 200), sb = readSteps(V.stepsB, b, 200), sc = readSeconds(V.seconds, a, b), sd = readSeed(V.seed, lim.seed_max);
    return { a, b, sa, sb, sc, sd };
  }
  function scheduleEstimate() {
    if (V.estTimer) clearTimeout(V.estTimer);
    V.estTimer = 0;
    // the time verdict does not depend on the description: it is asked as soon as the two models and the numbers are right
    const why = whyNotStartVid({ cat: V.cat, a: V.a, b: V.b, prompt: "x", running: false });
    if (!vEstBox || why) { V.est = null; paintEstimate(); return; }
    V.estTimer = setTimeout(async () => { V.estTimer = 0; await refreshEstimate(); }, 400);
  }
  async function fetchEstimate() {
    const f = vidForm();
    if (!f || !f.sa.ok || !f.sb.ok || !f.sc.ok) return null;
    const q = vidEstimateQuery({ a: V.a, b: V.b, size: V.size, seconds: f.sc.seconds, stepsA: f.sa.steps, stepsB: f.sb.steps });
    try { return await (await api("/compare/video/estimate" + q)).json(); } catch (e) { return null; }
  }
  async function refreshEstimate() {
    const seq = ++V.estSeq;
    const est = await fetchEstimate();
    if (seq !== V.estSeq) return;
    V.est = est;
    paintEstimate();
  }
  function paintEstimate() {
    if (!vEstBox) return;
    const lines = vidEstimateLines(V.est);
    if (!lines.length) { vEstBox.replaceChildren(); return; }
    vEstBox.replaceChildren(h("strong", {}, T("cmp_vid_est_h")), h("ul", { class: "cmp-metrics" }, ...lines.map((l) => h("li", {}, T(l.key, l.vars)))), h("p", { class: "hint" }, T("cmp_vid_est_note")));
  }
  // a run that is expected to take more than about ten minutes: the question, with the numbers, before anything starts
  function showVidConfirm(est) {
    V.confirm = true;
    const lines = vidEstimateLines(est);
    vConfirmBox.replaceChildren(h("strong", { id: "cmp-vid-confirm-h" }, T("cmp_vid_confirm_title")), h("p", { style: "margin:6px 0 0" }, T("cmp_vid_confirm_text", { min: Math.round(vidLim().long_secs / 60) })),
      h("ul", { class: "cmp-metrics" }, ...lines.map((l) => h("li", {}, T(l.key, l.vars)))), h("div", { class: "cmp-row" }, vConfirmOk));
    vConfirmBox.hidden = false;
    announce(T("cmp_vid_confirm_title") + ". " + T("cmp_vid_confirm_text", { min: Math.round(vidLim().long_secs / 60) }));
    if (vConfirmOk && vConfirmOk.focus) vConfirmOk.focus();
  }
  function hideVidConfirm() {
    V.confirm = false;
    if (vConfirmBox) { vConfirmBox.hidden = true; vConfirmBox.replaceChildren(); }
  }

  async function ackVidNotice() {
    try { await post("/videogen/notice", {}); } catch (e) { if (!isSession(e)) showVidErr(errText(e)); return; }
    if (V.cat) V.cat.notice_ack = true;
    V.notice = false;
    if (vNoticeBox) vNoticeBox.hidden = true;
    announce(T("cmp_vid_notice_done"));
    if (vStart && vStart.focus) vStart.focus();
    startVid(false); // the person clicked Compare before: "Understood" goes on with it, no second click
  }
  function showVidNotice() {
    V.notice = true;
    if (vNoticeBox) vNoticeBox.hidden = false;
    announce(T("cmp_vid_notice_title") + ". " + T("cmp_vid_notice_text"));
    const ok = document.getElementById("cmp-vid-notice-ok");
    if (ok && ok.focus) ok.focus();
  }

  // ---------------------------------------------------------------------------------------- the video tab: results
  const vidStateWord = (s) => (s.status === "running" ? T("cmp_vid_st_running") : T("cmp_st_" + s.status));

  function saveClip(i) {
    const s = V.run && V.run.sides[i];
    if (!s || !V.urls[i]) return;
    const a = h("a", { href: V.urls[i], download: vidFileName(Object.assign({}, s, { mime: V.kinds[i] || s.mime })), style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    announce(T("cmp_vid_saved"));
  }

  function vidSideCard(s, i) {
    const body = [h("h4", {}, T(i === 0 ? "cmp_model_a" : "cmp_model_b") + ": ", h("span", { class: "cmp-name" }, s.name)), h("p", { class: "cmp-state" }, vidStateWord(s))];
    if (s.status === "running") body.push(h("p", { class: "hint", id: "cmp-vid-prog-" + i }, ""));
    const ms = vidMetrics(s);
    if (ms.length) body.push(h("ul", { class: "cmp-metrics" }, ...ms.map((m) => h("li", {}, T(m.key, m.vars)))));
    if (s.error) body.push(h("p", { class: "cmp-err" }, typeof tm === "function" ? tm(s.error) : s.error));
    if (s.status === "done") {
      if (V.urls[i]) {
        const save = h("button", { type: "button", class: "btn sec", id: "cmp-vid-save-" + i, "aria-label": T("cmp_vid_save_for", { name: s.name }) }, T("cmp_vid_save"));
        save.onclick = () => saveClip(i);
        const view = vidIsPlayer(V.kinds[i] || s.mime)
          ? h("video", { class: "cmp-vid", id: "cmp-vid-player-" + i, src: V.urls[i], controls: "", playsinline: "", preload: "metadata", "aria-label": T("cmp_vid_alt", { name: s.name }) })
          : h("img", { class: "cmp-vid", id: "cmp-vid-player-" + i, src: V.urls[i], alt: T("cmp_vid_alt", { name: s.name }) });
        body.push(view, h("div", { class: "cmp-row" }, save));
      } else body.push(h("p", { class: "hint" }, T("cmp_vid_clip_loading")));
    }
    return h("div", { class: "cmp-side cmp-st-" + s.status }, ...body);
  }

  function paintVidResults(force) {
    if (!vRes) return;
    const v = V.run;
    const sig = vidViewSig(v) + "|" + V.urls.map((u) => (u ? 1 : 0)).join("");
    if (!force && sig === V.sig) return;
    V.sig = sig;
    if (!v) { vRes.replaceChildren(); return; }
    const kids = [h("h4", { id: "cmp-vid-res-h", class: "cmp-h" }, T("cmp_vid_res_h")), h("div", { class: "cmp-pair", role: "group", "aria-labelledby": "cmp-vid-res-h" }, ...v.sides.map(vidSideCard))];
    kids.push(h("p", { class: "hint cmp-note", id: "cmp-vid-note" }, T("cmp_vid_note", { w: v.width, h: v.height, seconds: v.seconds, seed: v.seed })));
    const note = vidSpeedNote(v);
    if (note) kids.push(h("p", { class: "cmp-note", id: "cmp-vid-speed-note" }, T(note.key, note.vars)));
    if (v.status !== "running") {
      const again = h("button", { type: "button", class: "btn sec", id: "cmp-vid-use-seed" }, T("cmp_vid_use_seed"));
      again.onclick = () => { V.seed = String(v.seed); const e = document.getElementById("cmp-vid-seed"); if (e) { e.value = V.seed; e.focus(); } announce(T("cmp_vid_seed_set", { seed: v.seed })); };
      kids.push(h("div", { class: "cmp-row" }, again));
    }
    vRes.replaceChildren(...kids);
    paintVidProgress();
  }
  // the step of the clip that is being made, written in place (the cards are not rebuilt on every poll)
  function paintVidProgress() {
    const v = V.run;
    if (!v) return;
    v.sides.forEach((s, i) => {
      const el = document.getElementById("cmp-vid-prog-" + i);
      if (!el || s.status !== "running") return;
      const st = vidStage(s), txt = T(st.key, st.vars);
      if (el.textContent !== txt) el.textContent = txt;
    });
  }

  function revokeClips() {
    for (const u of V.urls) if (u) { try { URL.revokeObjectURL(u); } catch (e) { /* ignore */ } }
    V.urls = [null, null]; V.kinds = [null, null]; V.fetching = [false, false];
  }
  // the clips are fetched once each, when its side is done; they live in the page (blob URLs) until the next comparison
  function fetchClips() {
    const v = V.run;
    if (!v) return;
    if (V.urlRun !== v.run) { revokeClips(); V.urlRun = v.run; }
    v.sides.forEach((s, i) => {
      if (s.status !== "done" || V.urls[i] || V.fetching[i]) return;
      V.fetching[i] = true;
      const run = v.run;
      api("/compare/video/result?side=" + (i === 0 ? "a" : "b")).then((r) => r.blob()).then((b) => {
        if (V.urlRun !== run) return;
        V.urls[i] = URL.createObjectURL(b);
        V.kinds[i] = (b && b.type) || s.mime || null;
        V.fetching[i] = false;
        paintVidResults(true);
      }).catch(() => { V.fetching[i] = false; });
    });
  }

  function setVidRun(run) {
    const prev = V.run;
    V.run = run;
    const say = vidAnnounceFor(prev, run);
    if (say) announce(T(say.key, say.vars));
    fetchClips();
    paintVidActions(); paintVidResults(false); paintVidProgress();
    if (vidRunning()) pollVid();
  }
  function pollVid() {
    if (V.polling) return;
    V.polling = setTimeout(async function tick() {
      V.polling = 0;
      if (!vidRunning()) return;
      const run = await fetchVidRun();
      if (run) setVidRun(run);
      if (vidRunning() && !V.polling) V.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function startVid(confirmed) {
    const why = vidStartWhy();
    if (why) { announce(T(why)); return; }
    if (!V.cat.notice_ack) { showVidNotice(); return; }
    const f = vidForm();
    const lim = vidLim();
    if (!f.sa.ok) { showVidErr(T("cmp_vid_err_steps", { name: f.a.name, max: f.sa.max })); return; }
    if (!f.sb.ok) { showVidErr(T("cmp_vid_err_steps", { name: f.b.name, max: f.sb.max })); return; }
    if (!f.sc.ok) { showVidErr(T("cmp_vid_err_seconds", { max: f.sc.max })); return; }
    if (!f.sd.ok) { showVidErr(T("cmp_vid_err_seed")); return; }
    showVidErr("");
    const body = { model_a: V.a, model_b: V.b, prompt: V.prompt.trim(), size: V.size, seconds: f.sc.seconds, steps_a: f.sa.steps, steps_b: f.sb.steps };
    if (f.sd.seed != null) body.seed = f.sd.seed;
    // the time verdict first: a run that is expected to take more than about ten minutes needs the person's yes (the server asks for it too)
    if (!confirmed) {
      const est = await fetchEstimate();
      if (est) { V.est = est; paintEstimate(); }
      if (vidNeedsConfirm(est)) { showVidConfirm(est); return; }
    } else body.confirm_long = true;
    hideVidConfirm();
    try {
      const j = await (await post("/compare/video/run", body)).json();
      V.sig = "";
      setVidRun(j.run);
      scrollToResults(vRes);
    } catch (e) {
      if (isSession(e)) return;
      const msg = String(e && e.message);
      // the notice was not read on this device after all (another browser, a reset): show it
      if (/err_cmp_vid_notice/.test(msg)) { if (V.cat) V.cat.notice_ack = false; showVidNotice(); return; }
      // the server judged the run long when the page did not (the estimate was not there yet): ask now
      if (/err_cmp_vid_confirm/.test(msg)) { const est = (await fetchEstimate()) || { sides: [] }; showVidConfirm(est); return; }
      showVidErr(errText(e));
    }
  }
  async function cancelVid() {
    try {
      const j = await (await post("/compare/video/cancel", {})).json();
      if (j.run) setVidRun(j.run);
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  async function activateVid() {
    if (!root) return;
    buildShell();
    if (!V.cat) renderVid();
    await loadVid();
    const run = await fetchVidRun();
    if (run) { V.run = run; fetchClips(); }
    renderVid();
    if (vidRunning()) pollVid();
  }

  // ---------------------------------------------------------------------------------------- start
  async function activate() {
    if (!root) return;
    if (!S.models) render();
    await load();
    // a comparison that is still going (the page was reloaded): follow it
    const run = await fetchRun();
    if (run) S.run = run;
    render();
    if (running()) poll();
    if (TAB === "own") window.evalsOpen(panelOwn);
    if (TAB === "img") activateImg();
    if (TAB === "vid") activateVid();
  }

  function init() {
    root = document.getElementById("cmp-screen");
    const tabBtn = document.getElementById("t-cmp");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: everything is painted again from the state (the text typed so far stays in S)
  window.cmpRelang = function () {
    if (!root) return;
    if (tabsEl) paintTabs();
    if (S.models) render();
    if (I.cat) renderImg();
    if (V.cat) renderVid();
    if (window.evalsRelang) window.evalsRelang();
  };
  init();
})();
