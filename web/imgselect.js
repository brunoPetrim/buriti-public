// Select an object in a photo (a70): the person puts points on the photo, SAM 2.1 (own engine) answers with a mask, and the object can be saved with
// a transparent background or as a black and white mask. The card sits under the other picture tools ("Create image", #imgsel-screen); the work runs in
// the server (`/api/imgtools/select/*`, owner only). Only the PATH of the photo is sent.
// Keyboard: the photo is one focusable box; the arrow keys move a cross, Enter adds a point there, Delete takes the last point back. Every action has a
// real button too, so it also works with a finger. The result is said in words (how much of the photo is selected), not only drawn.
// All DOM is built with h() (no HTML strings).
(function () {
  "use strict";
  const POLL_MS = 700;
  const STEP = 0.02, SMALL = 0.0025; // of the side of the photo: an arrow key, and with Shift
  const VIEW = 1024;                 // the longest side of the canvas
  const MAX_POINTS = 32;             // as in src/imgtools/select.rs

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(typeof t === "function" ? t(k) : k, o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("imgt_err_generic");

  // ---------- pure helpers (tested in tools/imgselect.test.js)
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  // the cross after an arrow key; null when the key is another one. `c` = { x, y } in 0..1 of the photo
  function moved(c, key, small) {
    const s = small ? SMALL : STEP;
    const d = new Map([["ArrowLeft", [-s, 0]], ["ArrowRight", [s, 0]], ["ArrowUp", [0, -s]], ["ArrowDown", [0, s]]]).get(key);
    return d ? { x: clamp(c.x + d[0], 0, 1), y: clamp(c.y + d[1], 0, 1) } : null;
  }
  // a click on the box `rect` as a place in 0..1 of the photo
  function placeOf(clientX, clientY, rect) {
    if (!rect.width || !rect.height) return { x: 0, y: 0 };
    return { x: clamp((clientX - rect.left) / rect.width, 0, 1), y: clamp((clientY - rect.top) / rect.height, 0, 1) };
  }
  // the points as the server wants them: pixels of the photo
  function toPixels(points, w, h) {
    return points.map((p) => ({ x: Math.round(p.x * w * 100) / 100, y: Math.round(p.y * h * 100) / 100, on: !!p.on }));
  }
  const pct = (v) => Math.round(v * 100);
  function fitSize(w, h, cap) {
    const k = Math.min(1, cap / Math.max(w, h, 1));
    return { w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
  }
  // the layer drawn over the photo: `grey` is one byte per pixel (0 or 255). Outside the object: a dark veil. The edge: a bright line with a dark one
  // beside it, so it can be seen on any photo and without telling colours apart. Inside: nothing.
  function veil(grey, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    const at = (x, y) => x >= 0 && y >= 0 && x < w && y < h && grey[y * w + x] > 127;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4, inside = at(x, y);
        const near = at(x - 1, y) || at(x + 1, y) || at(x, y - 1) || at(x, y + 1);
        const all = at(x - 1, y) && at(x + 1, y) && at(x, y - 1) && at(x, y + 1);
        if (inside && !all) { out[i] = out[i + 1] = out[i + 2] = 255; out[i + 3] = 255; }
        else if (!inside) out[i + 3] = near ? 255 : 150;
      }
    }
    return out;
  }
  // why the photo cannot be opened (a translation key; empty = it can)
  function whyNot(s) {
    if (!s.entry) return "imgt_why_loading";
    if (s.entry.installing) return "imgt_why_installing";
    if (!s.entry.installed) return "imgt_why_no_model";
    if (s.busy) return "imgt_why_busy";
    return "";
  }

  // ---------- state
  let built = false, root = null, UI = {}, CAT = null, SIG = "", timer = 0;
  let OPEN = null;       // { id, name, w, h, img } of the photo that is open
  let WAIT = null;       // the id of the job that reads a photo
  let POINTS = [], CROSS = { x: 0.5, y: 0.5 }, ADDING = true, PICK = 0;
  let ANSWER = null;     // { layer: canvas, covered, suggestions, pick }
  let TURN = 0, OUT = "", SAY = 0, SAVING = false, PENDING = false; // PENDING: the mask on the screen is not the one of the last point yet

  const entry = () => ((CAT && CAT.entries) || []).find((e) => e.kind === "select") || null;

  const CSS = "#imgsel-screen .imgsel-row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0; }"
    + " #imgsel-screen .imgsel-path { direction:ltr; text-align:start; overflow-wrap:anywhere; font-family:monospace; font-size:.85rem; }"
    + " #imgsel-screen .imgsel-stage { position:relative; direction:ltr; display:inline-block; max-width:100%; border:2px solid var(--field); border-radius:8px; cursor:crosshair; touch-action:manipulation; line-height:0; }"
    + " #imgsel-screen .imgsel-stage:focus-visible { outline:3px solid var(--accent, currentColor); outline-offset:2px; }"
    + " #imgsel-screen canvas { max-width:100%; max-height:70vh; height:auto; border-radius:6px; }"
    + " #imgsel-screen .btn[aria-disabled=true] { opacity:1; background:var(--card); color:var(--muted); border:1px dashed var(--field); cursor:not-allowed; }"
    + " #imgsel-screen .btn[aria-pressed=true] { outline:3px solid var(--accent, currentColor); outline-offset:1px; font-weight:700; }"
    + " @media (max-width:600px) { #imgsel-screen .imgsel-row .btn { min-height:44px; flex:1 1 45%; } }";

  const btn = (onclick, cls) => h("button", { type: "button", class: "btn sm " + (cls || ""), onclick });
  const off = (b) => b.getAttribute("aria-disabled") === "true";
  function setOff(b, v) { if (v) b.setAttribute("aria-disabled", "true"); else b.removeAttribute("aria-disabled"); }
  function setText(el, s) { if (el.textContent !== s) el.textContent = s; }

  function fail(x) {
    if (x && x.name === "SessionError") return;
    UI.err.textContent = errText(x); UI.err.hidden = false; announce(UI.err.textContent);
  }

  function build() {
    const u = UI;
    u.title = h("h3", { id: "imgsel-h" });
    u.intro = h("p", { class: "hint" });
    u.model = h("div");
    u.pick = btn(() => { if (!off(u.pick)) choose(); }, "");
    u.name = h("span", { class: "imgsel-path" });
    u.why = h("p", { class: "hint", id: "imgsel-why" });
    u.pick.setAttribute("aria-describedby", "imgsel-why");
    u.stop = btn(() => post("/imgtools/stop").catch(() => {}), "sec");
    u.line = h("p", { class: "hint" });
    u.err = h("p", { class: "hint", style: "color:var(--err)", hidden: "" });

    u.help = h("p", { class: "hint", id: "imgsel-help" });
    u.canvas = h("canvas", { "aria-hidden": "true" });
    // role application: the arrow keys must reach the page and not the reading keys of a screen reader
    u.stage = h("div", { class: "imgsel-stage", role: "application", tabindex: "0", "aria-describedby": "imgsel-help", onkeydown: onKey, onfocus: draw, onblur: draw }, u.canvas);
    u.stage.addEventListener("click", (ev) => {
      const p = placeOf(ev.clientX, ev.clientY, u.canvas.getBoundingClientRect());
      CROSS = p; addPoint();
    });
    u.add = btn(() => setAdding(true), "sec");
    u.leave = btn(() => setAdding(false), "sec");
    u.undo = btn(() => { if (!off(u.undo)) removePoint(POINTS.length - 1); }, "sec");
    u.clear = btn(() => { if (!off(u.clear)) { POINTS = []; changed(); } }, "sec");
    u.other = btn(() => { if (!off(u.other)) { PICK += 1; ask(); } }, "sec");
    u.status = h("p", { class: "hint" });
    u.listH = h("p", { class: "hint", id: "imgsel-list-h" });
    u.list = h("div", { class: "imgsel-row", role: "group", "aria-labelledby": "imgsel-list-h" });
    u.folder = btn(() => { if (typeof pickDir === "function") pickDir((p) => { OUT = p; announce(T("imgt_folder_picked", { path: p })); paint(); }); }, "sec");
    u.folderTxt = h("span", { class: "imgsel-path" });
    u.cut = btn(() => save("cutout"));
    u.mask = btn(() => save("mask"), "sec");
    u.close = btn(closePhoto, "sec");
    u.saved = h("p", { class: "imgsel-path" });
    u.work = h("div", { hidden: "" }, u.help, h("div", { class: "imgsel-row" }, u.add, u.leave), u.stage, u.status,
      h("div", { class: "imgsel-row" }, u.undo, u.clear, u.other), u.listH, u.list,
      h("div", { class: "imgsel-row" }, u.folder, u.folderTxt), h("div", { class: "imgsel-row" }, u.cut, u.mask, u.close), u.saved);
    root.append(h("div", { class: "card", role: "group", "aria-labelledby": "imgsel-h", style: "margin:12px 0" }, u.title, u.intro, u.model,
      h("div", { class: "imgsel-row" }, u.pick, u.stop, u.name), u.why, u.line, u.err, u.work));
  }

  function texts() {
    const u = UI;
    u.title.textContent = T("imgsel_title"); u.intro.textContent = T("imgsel_intro"); u.pick.textContent = T("imgsel_open"); u.stop.textContent = T("imgt_stop");
    u.help.textContent = T("imgsel_help"); u.stage.setAttribute("aria-label", T("imgsel_stage"));
    u.add.textContent = T("imgsel_mode_add"); u.leave.textContent = T("imgsel_mode_leave"); u.undo.textContent = T("imgsel_undo"); u.clear.textContent = T("imgsel_clear");
    u.other.textContent = T("imgsel_other"); u.listH.textContent = T("imgsel_points"); u.folder.textContent = T("imgt_pick_folder");
    u.cut.textContent = T("imgsel_save_cutout"); u.mask.textContent = T("imgsel_save_mask"); u.close.textContent = T("imgsel_close");
  }

  function paintModel() {
    const e = entry();
    const dl = (typeof DL !== "undefined" && DL && e && DL["imgtools:" + e.id]) || null;
    const sig = JSON.stringify([e, dl && [dl.state, dl.done], typeof LANG !== "undefined" ? LANG : ""]);
    if (sig === SIG) return; // nothing changed: the buttons keep the keyboard focus
    SIG = sig;
    UI.model.replaceChildren(...window.ImgTools.modelKids(e, refresh, fail));
  }

  function paint() {
    if (!built) return;
    const u = UI;
    paintModel();
    const why = WAIT ? "" : whyNot({ entry: entry(), busy: CAT && CAT.busy });
    setOff(u.pick, !!why || !!WAIT);
    setText(u.why, why ? T(why) : "");
    u.stop.hidden = !WAIT;
    setText(u.name, OPEN ? OPEN.name : "");
    u.work.hidden = !OPEN;
    if (!OPEN) return;
    u.add.setAttribute("aria-pressed", String(ADDING)); u.leave.setAttribute("aria-pressed", String(!ADDING));
    setOff(u.undo, !POINTS.length); setOff(u.clear, !POINTS.length);
    setOff(u.other, !(ANSWER && ANSWER.suggestions > 1));
    const ready = !!ANSWER && ANSWER.covered > 0 && !SAVING && !PENDING;
    setOff(u.cut, !ready); setOff(u.mask, !ready);
    setText(u.folderTxt, OUT || T("imgt_folder_same"));
    draw();
  }

  // ---------- the photo, the veil, the points and the cross
  function draw() {
    if (!OPEN) return;
    const c = UI.canvas, g = c.getContext("2d");
    g.clearRect(0, 0, c.width, c.height);
    g.drawImage(OPEN.img, 0, 0, c.width, c.height);
    if (ANSWER) g.drawImage(ANSWER.layer, 0, 0, c.width, c.height);
    const r = Math.max(9, Math.round(Math.max(c.width, c.height) / 70));
    for (const p of POINTS) {
      const x = p.x * c.width, y = p.y * c.height;
      g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = p.on ? "#ffffff" : "#000000"; g.fill();
      g.lineWidth = 3; g.strokeStyle = p.on ? "#000000" : "#ffffff"; g.stroke();
      // a plus or a minus: the kind of point does not depend on the colour
      g.beginPath(); g.moveTo(x - r / 2, y); g.lineTo(x + r / 2, y);
      if (p.on) { g.moveTo(x, y - r / 2); g.lineTo(x, y + r / 2); }
      g.stroke();
    }
    if (document.activeElement === UI.stage) {
      const x = CROSS.x * c.width, y = CROSS.y * c.height, l = 2 * r;
      for (const [w, s] of [[6, "#000000"], [2, "#ffffff"]]) {
        g.beginPath(); g.moveTo(x - l, y); g.lineTo(x + l, y); g.moveTo(x, y - l); g.lineTo(x, y + l); g.lineWidth = w; g.strokeStyle = s; g.stroke();
      }
    }
  }

  function paintList() {
    UI.list.replaceChildren(...POINTS.map((p, i) => {
      const b = btn(() => removePoint(i), "sec");
      b.textContent = T(p.on ? "imgsel_point_add" : "imgsel_point_leave", { n: i + 1, x: pct(p.x), y: pct(p.y) });
      b.setAttribute("aria-label", T("imgsel_point_remove", { point: b.textContent }));
      return b;
    }));
    UI.listH.hidden = !POINTS.length;
  }

  // ---------- actions
  function onKey(ev) {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const m = moved(CROSS, ev.key, ev.shiftKey);
    if (m) {
      CROSS = m; draw();
      clearTimeout(SAY); // said once, when the keys stop
      SAY = setTimeout(() => announce(T("imgsel_at", { x: pct(CROSS.x), y: pct(CROSS.y) })), 400);
    } else if (ev.key === "Enter" || ev.key === " ") addPoint();
    else if (ev.key === "Delete" || ev.key === "Backspace") removePoint(POINTS.length - 1);
    else return;
    ev.preventDefault();
  }
  function setAdding(v) { ADDING = v; paint(); }
  function addPoint() {
    if (!OPEN) return;
    if (POINTS.length >= MAX_POINTS) { announce(T("imgsel_too_many", { max: MAX_POINTS })); setText(UI.status, T("imgsel_too_many", { max: MAX_POINTS })); return; }
    POINTS.push({ x: CROSS.x, y: CROSS.y, on: ADDING });
    changed();
  }
  function removePoint(i) {
    if (i < 0 || i >= POINTS.length) return;
    const inList = UI.list.contains(document.activeElement);
    POINTS.splice(i, 1);
    changed();
    if (inList) (UI.list.children[Math.min(i, POINTS.length - 1)] || UI.stage).focus(); // the button that had the focus is gone
  }
  function changed() { PICK = 0; paintList(); ask(); }

  function layerOf(png) {
    return new Promise((ok, no) => {
      const im = new Image();
      im.onload = () => {
        const c = document.createElement("canvas"); c.width = im.naturalWidth; c.height = im.naturalHeight;
        const g = c.getContext("2d"); g.drawImage(im, 0, 0);
        const d = g.getImageData(0, 0, c.width, c.height);
        const grey = new Uint8Array(c.width * c.height);
        for (let i = 0; i < grey.length; i++) grey[i] = d.data[i * 4];
        d.data.set(veil(grey, c.width, c.height));
        g.putImageData(d, 0, 0);
        ok(c);
      };
      im.onerror = () => no(new Error(T("imgt_err_generic")));
      im.src = "data:image/png;base64," + png;
    });
  }

  async function ask() {
    const turn = ++TURN; // only the answer to the last question counts
    UI.err.hidden = true; UI.saved.textContent = "";
    if (!POINTS.length) { ANSWER = null; PENDING = false; setText(UI.status, T("imgsel_no_points")); announce(T("imgsel_no_points")); paint(); return; }
    PENDING = true; setText(UI.status, T("imgsel_thinking")); paint();
    try {
      const r = await (await post("/imgtools/select/points", { id: OPEN.id, points: toPixels(POINTS, OPEN.w, OPEN.h), pick: PICK })).json();
      const layer = await layerOf(r.png);
      if (turn !== TURN) return;
      PENDING = false; ANSWER = { layer, covered: r.covered, suggestions: r.suggestions, pick: r.pick };
      const p = r.covered > 0 && r.covered < 1 ? "<1" : String(Math.round(r.covered));
      const m = r.covered > 0 ? T("imgsel_selected", { percent: p, n: r.pick + 1, total: r.suggestions }) : T("imgsel_nothing");
      setText(UI.status, m); announce(m);
    } catch (x) {
      if (turn !== TURN) return;
      PENDING = false; ANSWER = null; setText(UI.status, ""); fail(x);
    }
    paint();
  }

  function choose() {
    const pick = (p) => {
      if (!window.ImgTools.isImagePath(p)) { fail({ message: T("imgt_err_not_picture") }); return; }
      openPhoto(p);
    };
    pick.kind = "images";
    if (typeof browseDocs === "function") browseDocs(pick);
  }

  async function openPhoto(path) {
    UI.err.hidden = true;
    reset();
    try {
      const job = await (await post("/imgtools/select/open", { path })).json();
      WAIT = job.id; setText(UI.line, T("imgsel_reading")); announce(T("imgsel_reading")); paint();
      const done = await waitFor(job.id);
      WAIT = null; setText(UI.line, "");
      if (done.state === "stopped") { setText(UI.line, T("imgt_stopped")); announce(T("imgt_stopped")); paint(); return; }
      if (done.state !== "done") { fail({ message: done.error }); paint(); return; }
      const url = URL.createObjectURL(await (await api("/imgtools/file/" + job.id + "/source")).blob());
      const img = await new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error(T("imgt_err_generic"))); i.src = url; });
      OPEN = { id: job.id, name: window.ImgTools.baseName(path), w: done.width, h: done.height, img, url };
      const s = fitSize(OPEN.w, OPEN.h, VIEW);
      UI.canvas.width = s.w; UI.canvas.height = s.h;
      const m = T("imgsel_ready", { name: OPEN.name });
      setText(UI.status, m); announce(m);
      paintList(); paint(); UI.stage.focus();
    } catch (x) { WAIT = null; setText(UI.line, ""); fail(x); paint(); }
    refresh();
  }
  async function waitFor(id) {
    for (;;) {
      const jobs = (await (await api("/imgtools/jobs")).json()).jobs || [];
      const j = jobs.find((x) => x.id === id);
      if (!j) throw new Error(T("imgt_err_generic"));
      if (j.state !== "running" && j.state !== "stopping") return j;
      await new Promise((ok) => setTimeout(ok, POLL_MS));
    }
  }

  function reset() {
    TURN++; // an answer on its way is for the old photo
    if (OPEN) URL.revokeObjectURL(OPEN.url);
    OPEN = null; ANSWER = null; PENDING = false; POINTS = []; PICK = 0; CROSS = { x: 0.5, y: 0.5 }; ADDING = true; OUT = ""; UI.saved.textContent = "";
  }
  function closePhoto() {
    const id = OPEN && OPEN.id;
    reset(); paint(); UI.pick.focus(); announce(T("imgsel_closed"));
    if (id) post("/imgtools/select/close", { id }).catch(() => {});
  }

  async function save(what) {
    if (off(what === "mask" ? UI.mask : UI.cut)) return;
    UI.err.hidden = true; SAVING = true; paint();
    const body = { id: OPEN.id, points: toPixels(POINTS, OPEN.w, OPEN.h), pick: PICK, what };
    if (OUT) body.out_dir = OUT;
    try {
      const r = await (await post("/imgtools/select/save", body)).json();
      const m = T("imgt_saved_as", { path: r.out_path });
      UI.saved.textContent = m; announce(m);
    } catch (x) { fail(x); }
    SAVING = false; paint();
  }

  // ---------- the list of models (only while the screen is open)
  async function refresh() {
    try { CAT = await (await api("/imgtools/models")).json(); paint(); } catch (x) { /* the next turn tries again */ }
  }
  function loop() {
    const sec = document.getElementById("s-img");
    if (sec && sec.classList.contains("on") && !WAIT) refresh();
    timer = setTimeout(loop, 2000);
  }

  function init() {
    root = document.getElementById("imgsel-screen");
    if (!root || built || !window.ImgTools) return;
    const css = document.createElement("style"); css.textContent = CSS; document.head.append(css);
    build(); built = true; texts(); paintList(); paint(); refresh();
    timer = setTimeout(loop, 2000);
  }
  function relang() {
    if (!built) return;
    texts(); SIG = ""; paintList();
    setText(UI.status, OPEN ? T(ANSWER ? "imgsel_selected" : "imgsel_no_points", ANSWER ? { percent: Math.round(ANSWER.covered), n: ANSWER.pick + 1, total: ANSWER.suggestions } : {}) : "");
    paint();
  }

  const api_ = { moved, placeOf, toPixels, fitSize, veil, whyNot, STEP, SMALL, MAX_POINTS };
  if (typeof window !== "undefined") { window.ImgSelect = api_; window.imgselRelang = relang; }
  if (typeof module !== "undefined" && module.exports) module.exports = api_;
  if (typeof document !== "undefined" && typeof window !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
  }
})();
