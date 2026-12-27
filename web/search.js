// Search in the user's own documents (D104): the "My documents" dialog (attach or point to a path, with the difference
// explained), the list of indexes, and the passages added to a question. Loaded after the page script and uses its helpers.
let SEARCH = null; // {id, path} of the index answering the questions, or null
let SRCH_N = "0"; // passages per question; "0" = automatic
let SRCH = null; // last answer of GET /api/search
let SRCH_PICK = null; // last answer of POST /api/search/inspect
let srchSig = "", srchJobSaid = "";
let SRCH_EMB = ""; // catalog id of the embedding model chosen for a new index; "" = the one the server suggests (D142)
try { SEARCH = JSON.parse(sessionStorage.getItem("buriti-search") || "null"); SRCH_N = localStorage.getItem("buriti-search-n") || "0"; SRCH_EMB = localStorage.getItem("buriti-search-emb") || ""; } catch {}
let SRCH_RR = ""; // file of the reranker that drops the unrelated passages; "" = the check is off (the default)
try { SRCH_RR = localStorage.getItem("buriti-search-rerank") || ""; } catch {}

// ---- pure part: tested by tools/search-cite.test.js, which loads the text between this line and the end marker
// Letters left in an answer after the citation shapes a small model copies from the prompt are taken out: `[file: NAME]`,
// `[n] file: NAME`, `Passage n, from the file "NAME" (part p of q):` and fences with nothing inside. Returns {cut, letters}.
function srchStrip(text) {
  let cut = 0;
  const drop = (re) => { text = text.replace(re, () => { cut++; return " "; }); };
  drop(/\[\s*file\s*:[^\]\n]*\]/gi);
  drop(/\[\d+\]\s*file\s*:[^\n,\]()]*(\(\s*part\s+\d+\s+of\s+\d+\s*\))?/gi);
  drop(/Passage\s+\d+\s*,\s*from the file\s*"[^"\n]*"(\s*\(part\s+\d+\s+of\s+\d+\))?\s*:?/gi);
  drop(/`{3,}[\w+#.-]*[ \t]*\n?\s*`{3,}/g); // an opening fence may carry one language word, never a sentence
  return { cut, letters: (text.match(/\p{L}/gu) || []).length };
}
// true when the answer is only citations and empty fences (something was cut and fewer than 20 letters remain); an answer
// with no citation shape in it is never flagged, however short
function srchOnlyCitations(text) {
  const r = srchStrip(String(text || ""));
  return r.cut > 0 && r.letters < 20;
}
// "Ask again without the search" (A18): the button under a citations-only answer arms this for ONE send of the same question,
// within SRCH_SKIP_MS; the next call of srchSkipTake always clears it, so the search is never left off by mistake.
const SRCH_SKIP_MS = 60000;
let srchSkipText = null, srchSkipAt = 0;
function srchSkipArm(text, now) { srchSkipText = String(text || "").trim() || null; srchSkipAt = now; }
function srchSkipTake(text, now) {
  const hit = srchSkipText !== null && srchSkipText === String(text || "").trim() && now - srchSkipAt <= SRCH_SKIP_MS;
  srchSkipText = null;
  return hit;
}
// Relevance check with a reranker (ROADMAP 29), off by default. `list` = the `rerankers` of GET /api/search, `file` = the choice that is kept.
// "off" | "none" (nothing installed) | "gone" (the chosen file is not installed any more) | "memory" | "engine" | "on"
function srchRrState(list, file) {
  const inst = (list || []).filter((x) => x && x.installed);
  if (!file) return inst.length ? "off" : "none";
  const e = inst.find((x) => x.file === file);
  if (!e) return "gone";
  if (!e.engine_ready) return "engine";
  return e.fits ? "on" : "memory";
}
// the reranker the checkbox turns on: the first installed one that can run now, else the first installed one ("" = none)
function srchRrPick(list) {
  const inst = (list || []).filter((x) => x && x.installed);
  const e = inst.find((x) => x.usable) || inst[0];
  return e ? e.file : "";
}
// the fields a question adds; nothing at all while the check is off (the request is then the same as before)
function srchRrFields(file, first) {
  if (!file) return {};
  return Object.assign({ rerank: true, rerank_cut: true, rerank_model: file }, first ? { rerank_if_fresh: true } : {});
}
// the lines under the answer about the check, as [key, vars]; empty when no check was asked
function srchRrNotes(r) {
  if (!r || !r.rerank) return [];
  if (r.rerank !== "applied") {
    const why = { rerank_missing: "srch_rr_no_model", rerank_engine_missing: "srch_rr_no_engine", rerank_memory: "srch_rr_no_memory" }[r.rerank] || "srch_rr_no_failed";
    return [[why, {}], ["srch_rr_not_run", {}]];
  }
  const out = [];
  if (r.rerank_dropped > 0) out.push(["search_rerank_dropped", { n: r.rerank_dropped }]);
  if (!(r.sources || []).length) out.push(["srch_rr_nothing", {}]);
  return out;
}
// ---- end of pure part

const srchDlg = () => $("srchdlg");
const srchSet = (v) => {
  SEARCH = v;
  try { if (v) sessionStorage.setItem("buriti-search", JSON.stringify(v)); else sessionStorage.removeItem("buriti-search"); } catch {}
  renderSearchBar();
};
const srchNum = (n) => Number(n || 0).toLocaleString(LANG);
const srchSleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- the line above the message box while an index is in use
function renderSearchBar() {
  const bar = $("srch-bar");
  const sig = LANG + "|" + (SEARCH ? SEARCH.id + SEARCH.path : "") + "|" + SRCH_N + "|" + SRCH_RR;
  if (bar.dataset.sig === sig) return;
  bar.dataset.sig = sig;
  bar.hidden = !SEARCH;
  if (!SEARCH) return bar.replaceChildren();
  const sel = h("select", { id: "srch-n" }, ["0", "2", "4", "8", "16"].map((v) => h("option", { value: v }, v === "0" ? t("srch_n_auto") : v)));
  sel.value = SRCH_N;
  sel.onchange = () => { SRCH_N = sel.value; try { localStorage.setItem("buriti-search-n", SRCH_N); } catch {} };
  bar.replaceChildren(ico("folder", 16), h("span", { class: "chip ok", id: "srch-chip" }, t("srch_chip")), h("span", { class: "where" }, fmt(t("srch_active"), { path: SEARCH.path })),
    SRCH_RR ? h("span", { class: "chip", id: "srch-rr-chip" }, t("srch_rr_chip")) : "",
    h("label", { for: "srch-n" }, t("srch_n_label")), sel,
    h("button", { type: "button", class: "btn sec sm", onclick: () => { srchSet(null); focusAttach("docs-btn"); announce(t("srch_off_said")); } }, t("srch_off")));
}

// ---------- the dialog
async function openDocs() {
  srchDlg().showModal();
  SRCH_PICK = null; srchSig = "";
  renderPick();
  await refreshSearch();
}
async function refreshSearch() {
  try { SRCH = await (await api("/search")).json(); $("srch-err").textContent = ""; }
  catch (e) { $("srch-err").textContent = t("error") + ": " + tm(e.message); return; }
  renderJob(); renderRerank(); renderIndexes();
}
// ---------- the relevance check: the choice of a reranker, with what it costs and what was measured, before it is turned on
function srchRrSet(file) {
  SRCH_RR = file || "";
  try { if (SRCH_RR) localStorage.setItem("buriti-search-rerank", SRCH_RR); else localStorage.removeItem("buriti-search-rerank"); } catch {}
  renderRerank(); renderSearchBar();
}
function renderRerank() {
  const box = $("srch-rr"), list = (SRCH && SRCH.rerankers) || [];
  const inst = list.filter((x) => x.installed), state = srchRrState(list, SRCH_RR);
  const sig = LANG + JSON.stringify([SRCH_RR, state, inst.map((x) => [x.file, x.usable])]);
  if (box.dataset.sig === sig && !box.hidden) return;
  box.dataset.sig = sig; box.hidden = false;
  const focused = document.activeElement && box.contains(document.activeElement) ? document.activeElement.id : null;
  const chk = h("input", { type: "checkbox", id: "srch-rr-on", "aria-describedby": "srch-rr-cost srch-rr-state" });
  chk.checked = !!SRCH_RR;
  chk.disabled = !SRCH_RR && !inst.length;
  chk.onchange = () => { srchRrSet(chk.checked ? srchRrPick(list) : ""); announce(t(SRCH_RR ? "srch_rr_said_on" : "srch_rr_said_off")); };
  const sel = h("select", { id: "srch-rr-model" }, inst.map((x) => h("option", { value: x.file }, x.name)));
  if (SRCH_RR) sel.value = SRCH_RR;
  sel.onchange = () => srchRrSet(sel.value);
  const why = { none: "srch_rr_none", gone: "srch_rr_no_model", memory: "srch_rr_no_memory", engine: "srch_rr_no_engine" }[state];
  box.replaceChildren(...[
    h("h3", { id: "srch-rr-h" }, t("srch_rr_h")),
    h("label", { class: "check" }, chk, " ", t("srch_rr_on")),
    h("p", { class: "hint", id: "srch-rr-cost" }, t("srch_rr_cost")),
    h("p", { class: "hint" }, t("srch_rr_measured")),
    SRCH_RR && inst.length && state !== "gone" ? h("div", { class: "row" }, h("label", { for: "srch-rr-model" }, t("srch_rr_model")), sel) : null,
    h("p", { class: "hint", id: "srch-rr-state" }, why ? t(why) : ""),
    state === "none" || state === "gone" ? h("button", { type: "button", id: "srch-rr-models", class: "btn sec sm", onclick: () => { srchDlg().close(); goTab("models"); } }, t("srch_rr_models")) : null].filter(Boolean));
  if (focused && $(focused)) $(focused).focus();
}
let srchTick = 0;
setInterval(() => {
  if (!$("srchdlg") || !srchDlg().open || !SRCH) return;
  // the status of "keep updated" changes by itself, slowly: look every 15 seconds while the window is open
  if (SRCH.indexes.some((i) => i.watch) && ++srchTick % 15 === 0) refreshSearch();
  const downloading = SRCH.embedder && (SRCH.embedder.list || [SRCH.embedder]).some((x) => !x.installed && DL[x.catalog_id]);
  if ((SRCH.job && SRCH.job.state === "running") || downloading) refreshSearch().then(() => SRCH_PICK && renderPick());
}, 1000);

function jobText(j) {
  if (j.phase === "vectors") {
    let s = fmt(t("srch_vectors"), { done: srchNum(j.done), total: srchNum(j.total) });
    if (j.done > 0 && j.seconds > 5) s += " — " + fmt(t("srch_eta"), { min: srchNum(Math.max(1, Math.ceil((j.seconds * (j.total - j.done)) / j.done / 60))) });
    return s;
  }
  return j.phase === "reading" ? fmt(t("srch_reading"), { done: srchNum(j.done), total: srchNum(j.total) }) : t("srch_saving");
}
function renderJob() {
  const box = $("srch-job"), j = SRCH && SRCH.job;
  box.hidden = !j;
  if (!j) return;
  const running = j.state === "running";
  $("srch-job-t").textContent = running ? jobText(j) : j.state === "done" ? t("srch_ready") : j.state === "cancelled" ? t("err_cancelled") : tm(j.error || "");
  $("srch-job-p").hidden = !running;
  $("srch-job-p").value = j.total ? Math.round((j.done / j.total) * 100) : 0;
  $("srch-job-x").hidden = !running;
  // said once per change of state, not at every second of progress
  const said = j.id + j.state + (running ? j.phase : "");
  if (said !== srchJobSaid) { srchJobSaid = said; announce($("srch-job-t").textContent); }
}

// the line that tells what "keep updated" is doing for one index
function watchText(x) {
  const w = SRCH.watch || {}, s = (w.items || {})[x.id] || { state: "waiting" };
  const when = s.last_scan ? new Date(s.last_scan * 1000).toLocaleString(LANG) : "";
  const min = srchNum(Math.max(1, Math.round((w.interval || 600) / 60)));
  if (w.paused) return t("srch_watch_paused");
  if (x.partial && s.state !== "scanning") return t("srch_watch_stopped");
  switch (s.state) {
    case "ok": return fmt(t("srch_watch_ok"), { when });
    case "updated": return fmt(t("srch_watch_updated"), { when, n: srchNum(s.updated_files) });
    case "scanning": return fmt(t("srch_watch_scanning"), { n: srchNum(s.pending) });
    case "missing": return fmt(t("srch_watch_missing"), { when });
    case "error": return fmt(t("srch_watch_error"), { when, error: tm(s.error || "") });
    case "stopped": return t("srch_watch_stopped");
    case "wait_chat": return t("srch_watch_wait_chat");
    case "wait_battery": return t("srch_watch_wait_battery");
    default: return fmt(t("srch_watch_never"), { min });
  }
}
async function setWatch(x, on) {
  try { await post("/search/" + x.id + "/watch", { on }); if (on) announce(t("srch_watch") + ": " + x.path); } catch (e) { $("srch-err").textContent = tm(e.message); }
  await refreshSearch();
}
async function setWatchPause(paused) {
  try { await post("/search/pause", { paused }); announce(paused ? t("srch_watch_paused") : t("srch_watch_resume")); } catch (e) { $("srch-err").textContent = tm(e.message); }
  await refreshSearch();
}

function renderIndexes() {
  const box = $("srch-list");
  const sig = LANG + "|" + JSON.stringify([SRCH.indexes, SRCH.damaged, SEARCH && SEARCH.id, SRCH.job && SRCH.job.state, SRCH.watch]);
  if (sig === srchSig) return;
  srchSig = sig;
  // the list is redrawn when a status line changes: keep the keyboard where it was
  const focused = document.activeElement && box.contains(document.activeElement) ? document.activeElement.id : null;
  const busy = SRCH.job && SRCH.job.state === "running";
  const rows = SRCH.indexes.map((x) => h("li", { class: "card" },
    h("code", {}, x.path),
    h("div", { class: "hint" }, [fmt(t("srch_info"), { files: srchNum(x.files), passages: srchNum(x.passages) }), x.model ? t("srch_by_meaning") + " (" + x.model.replace(/\.gguf$/i, "") + ")" : t("srch_by_words"), new Date(x.updated * 1000).toLocaleString(LANG)].join(" · ")),
    x.partial ? h("div", { class: "hint" }, t("srch_stopped")) : x.without_vector ? h("div", { class: "hint" }, t("srch_partial")) : null,
    h("label", { class: "check" }, h("input", Object.assign({ type: "checkbox", id: "srch-watch-" + x.id, "aria-describedby": "srch-watch-s-" + x.id, onchange: (ev) => setWatch(x, ev.target.checked) }, x.watch ? { checked: true } : {})), " ", t("srch_watch")),
    x.watch ? h("div", { class: "hint", id: "srch-watch-s-" + x.id }, watchText(x)) : h("div", { class: "hint", id: "srch-watch-s-" + x.id }, fmt(t("srch_watch_help"), { min: srchNum(Math.max(1, Math.round(((SRCH.watch && SRCH.watch.interval) || 600) / 60))) })),
    x.watch ? h("button", { type: "button", id: "srch-watch-p-" + x.id, class: "btn sec sm", onclick: () => setWatchPause(!(SRCH.watch && SRCH.watch.paused)) }, t(SRCH.watch && SRCH.watch.paused ? "srch_watch_resume" : "srch_watch_pause")) : null,
    x.failed ? h("details", { class: "hint" }, h("summary", {}, fmt(t("srch_failed"), { n: srchNum(x.failed) })), h("ul", {}, x.problems.map(([f, e]) => h("li", {}, h("code", {}, f), " ", tm(e))))) : null,
    h("div", { class: "row" },
      h("button", { type: "button", class: "btn sm", "aria-label": t("srch_use") + ": " + x.path, onclick: () => useIndex(x) }, t("srch_use")),
      h("button", Object.assign({ type: "button", class: "btn sec sm", "aria-label": t("srch_update") + ": " + x.path, onclick: () => updateIndex(x.id, true) }, busy ? { "aria-disabled": "true" } : {}), t("srch_update")),
      h("button", { type: "button", class: "btn sec sm", "aria-label": t("srch_delete") + ": " + x.path, onclick: () => deleteIndex(x.id) }, t("srch_delete")))));
  for (const id of SRCH.damaged) rows.push(h("li", { class: "card warn" }, t("err_search_damaged"), " ",
    h("button", { type: "button", class: "btn sec sm", onclick: () => deleteIndex(id) }, t("srch_delete"))));
  box.replaceChildren(...(rows.length ? rows : [h("li", { class: "hint" }, t("srch_list_empty"))]));
  if (focused && $(focused)) $(focused).focus();
}
function useIndex(x) { srchSet({ id: x.id, path: x.path }); srchDlg().close(); $("input").focus(); announce(fmt(t("srch_active"), { path: x.path })); }
async function updateIndex(id, verify) {
  try { await post("/search/" + id + "/update", { verify }); } catch (e) { $("srch-err").textContent = tm(e.message); }
  await refreshSearch();
}
async function deleteIndex(id) {
  if (!confirm(t("srch_delete_confirm"))) return;
  try { await api("/search/" + id, { method: "DELETE" }); } catch (e) { $("srch-err").textContent = tm(e.message); }
  if (SEARCH && SEARCH.id === id) srchSet(null);
  await refreshSearch();
  $("srch-choose").focus();
}

// ---------- what was chosen: the numbers, the advice and both ways
async function pickDocs(path) {
  const box = $("srch-pick");
  SRCH_PICK = null; box.hidden = false; delete box.dataset.sig; box.replaceChildren(h("p", { class: "hint" }, t("srch_looking")));
  announce(t("srch_looking"));
  try {
    SRCH_PICK = await (await post("/search/inspect", { path })).json();
    renderPick();
    announce(t("srch_why_" + SRCH_PICK.advice.reason));
  } catch (e) { box.replaceChildren(h("p", { class: "hint", style: "color:var(--err)" }, tm(e.message))); announce(tm(e.message)); }
}
function renderPick() {
  const box = $("srch-pick"), p = SRCH_PICK;
  if (!p) { box.hidden = true; delete box.dataset.sig; return box.replaceChildren(); }
  const base = (SRCH && SRCH.embedder) || p.embedder, models = base.list || [base];
  // the user's choice, else the suggested one (installed default, or the recommended for this memory)
  const a = p.advice, e = models.find((x) => x.catalog_id === SRCH_EMB) || base;
  const mb = (e.download_bytes / 1e6).toFixed(0) + " MB";
  const dl = DL[e.catalog_id];
  const sig = LANG + JSON.stringify([!!($("srch-images") && $("srch-images").checked), p, e, models.length, dl && [dl.state, dl.done]]);
  if (box.dataset.sig === sig && !box.hidden) return;
  box.dataset.sig = sig; box.hidden = false;
  const focused = document.activeElement && box.contains(document.activeElement) ? document.activeElement.id : null;
  const left = p.unsupported + p.too_big + p.links + p.too_deep;
  const words = h("input", { type: "checkbox", id: "srch-words" });
  words.checked = !!($("srch-words") && $("srch-words").checked);
  const pics = h("input", { type: "checkbox", id: "srch-images" });
  pics.checked = !!($("srch-images") && $("srch-images").checked);
  pics.disabled = !p.vision;
  // a folder of pictures only has no document to index until pictures are read
  pics.onchange = () => { delete box.dataset.sig; renderPick(); $("srch-images").focus(); };
  const mark = (way) => (a.recommended === way ? " (" + t("srch_rec") + ")" : "");
  const button = (id, way, ok, label, onclick) => h("button", Object.assign({ type: "button", id, class: a.recommended === way ? "btn" : "btn sec", onclick: ok ? onclick : () => announce(t("srch_why_" + a.reason)) }, ok ? {} : { "aria-disabled": "true" }), label + mark(way));
  const meaning = e.usable !== undefined ? e.usable : e.installed && e.fits;
  const pickEmb = h("select", { id: "srch-emb" }, models.map((x) => h("option", { value: x.catalog_id }, x.name + (x.recommended ? " (" + t("srch_rec") + ")" : "") + (x.installed ? "" : " - " + (x.download_bytes / 1e6).toFixed(0) + " MB"))));
  pickEmb.value = e.catalog_id;
  pickEmb.onchange = () => { SRCH_EMB = pickEmb.value; try { localStorage.setItem("buriti-search-emb", SRCH_EMB); } catch {} renderPick(); $("srch-emb") && $("srch-emb").focus(); };
  box.replaceChildren(...[ // absent lines are null: replaceChildren would print the word
    h("code", {}, p.path),
    h("div", { class: "hint" }, fmt(t("srch_found"), { files: srchNum(p.files), size: fmtSize(p.bytes) })),
    p.tokens != null ? h("div", { class: "hint" }, fmt(t("srch_tokens"), { tokens: srchNum(p.tokens), ctx: srchNum(p.ctx_size) })) : null,
    h("div", { class: "hint" }, fmt(t("srch_machine"), { ram: (p.machine.ram_mb / 1024).toFixed(1), threads: p.machine.threads })),
    left ? h("div", { class: "hint" }, fmt(t("srch_skipped"), { n: srchNum(left) })) : null,
    h("p", {}, h("strong", {}, t("srch_why_" + a.reason))),
    a.context_needed ? h("div", { class: "hint" }, fmt(t("srch_raise"), { n: srchNum(a.context_needed) })) : null,
    models.length > 1 ? h("div", { class: "row" }, h("label", { for: "srch-emb" }, t("srch_emb_label")), pickEmb) : null,
    h("div", { class: "hint" }, t(meaning ? "srch_mode_meaning" : "srch_mode_words")),
    !e.installed ? h("div", { class: "hint" }, fmt(t("srch_model_none"), { size: mb }), " ",
      dl && dl.state === "running" ? dlBox(e.catalog_id) : h("button", { type: "button", id: "srch-dl", class: "btn sec sm", onclick: () => post("/catalog/download", { id: e.catalog_id }).then(pollDownloads).then(refreshSearch).then(renderPick).catch((x) => alert(tm(x.message))) }, t("srch_model_dl")),
      dl && dl.state === "error" ? dlBox(e.catalog_id) : null) : null,
    licenceOfCatalog(e.catalog_id),
    e.installed && e.engine_ready === false ? h("div", { class: "hint" }, t("srch_emb_need_engine")) : null,
    e.installed && e.engine_ready !== false && !e.fits ? h("div", { class: "hint" }, t("srch_model_nofit")) : null,
    meaning ? h("label", { class: "check" }, words, " ", t("srch_words_only")) : null,
    h("label", { class: "check" }, pics, " ", t("srch_images")),
    p.images ? h("div", { class: "hint" }, fmt(t("srch_images_found"), { n: srchNum(p.images) })) : null,
    p.vision ? null : h("div", { class: "hint" }, t("srch_images_novision")),
    h("div", { class: "row" },
      p.is_dir ? null : button("srch-do-attach", "attach", a.attach_ok, t("srch_attach_now"), () => attachPath(p.path)),
      button("srch-do-index", "search", a.search_ok || (pics.checked && p.images > 0), t("srch_index_now"), () => indexPath(p.path)),
      p.existing ? h("button", { type: "button", id: "srch-do-use", class: "btn sec", onclick: () => useIndex({ id: p.existing, path: p.path }) }, t("srch_use")) : null),
    h("p", { class: "hint", id: "srch-pick-err", style: "color:var(--err)" })].filter(Boolean));
  if (focused && $(focused)) $(focused).focus();
}
async function attachPath(path) {
  if (PENDING.length >= ATT_MAX_N) { $("srch-pick-err").textContent = fmt(t("att_too_many"), { n: ATT_MAX_N }); return; }
  try {
    const r = await (await post("/search/read", { path })).json();
    PENDING.push({ id: "a" + ++attSeq, name: r.name, size: r.size, kind: r.kind, status: "ready", text: r.text });
    srchDlg().close(); setNote(""); renderAttach(); announce(fmt(t("att_added"), { name: r.name })); $("input").focus();
  } catch (e) { $("srch-pick-err").textContent = tm(e.message); announce(tm(e.message)); }
}
async function indexPath(path) {
  const words = !!($("srch-words") && $("srch-words").checked);
  try {
    // the model is named only when it is usable here; otherwise the server decides (words, or the default it has)
    const base = (SRCH && SRCH.embedder) || (SRCH_PICK && SRCH_PICK.embedder) || {};
    const chosen = (base.list || []).find((x) => x.catalog_id === SRCH_EMB);
    const body = { path, words_only: words, read_images: !!($("srch-images") && $("srch-images").checked) };
    if (chosen && chosen.usable && !words) body.embedder = chosen.file;
    await post("/search/index", body);
    SRCH_PICK = null; renderPick(); await refreshSearch(); $("srch-job-x").focus();
  } catch (e) { $("srch-pick-err").textContent = tm(e.message); announce(tm(e.message)); }
}

// ---------- a question: the passages that go before it
// `first`: with the relevance check on, an index that is out of date is updated before the slow check, so the check runs only once
async function srchQuery(question, used, first) {
  const body = Object.assign({ question, used_tokens: used, passages: +SRCH_N }, srchRrFields(SRCH_RR, first));
  // the Stop button of the answer stops the wait for the passages too
  return (await post("/search/" + SEARCH.id + "/query", body, CHAT_CTL ? CHAT_CTL.signal : undefined)).json();
}
// waits for the update of the index that is in use; false = it did not finish well
async function srchWait(id) {
  for (;;) {
    await srchSleep(500);
    const j = (await (await api("/search")).json()).job;
    if (!j || j.id !== id) return false;
    if (j.state !== "running") return j.state === "done";
  }
}
// `say` puts a line in the place of the answer while it is being prepared
// A short question ("and the second one?") says little by itself: it is searched together with the one before.
// A heuristic on purpose: rewriting it with the model would cost a whole answer on a weak computer.
const srchWithPrevious = (question, previous) => (previous && question.length < 60 ? previous.slice(0, 300) + "\n" + question : question);
async function searchFor(asked, used, say, previous) {
  const question = srchWithPrevious(asked, previous);
  const slow = SRCH_RR ? "srch_rr_running" : "srch_searching";
  say(t(slow));
  const id = SEARCH.id;
  let r = await srchQuery(question, used, true);
  if (r.stale) {
    say(t("srch_updating"));
    let updated = false;
    try {
      await post("/search/" + id + "/update", { verify: false });
      updated = await srchWait(id);
    } catch (e) { console.warn(e); } // the answer still comes from the last index
    if (updated || r.rerank === "stale") {
      say(t(slow));
      try { r = await srchQuery(question, used, false); } catch (e) { console.warn(e); }
    }
  }
  return r;
}
// notes shown under the answer
function searchNotes(r) {
  const out = [];
  const key = { words_chosen: "srch_note_words", no_model: "srch_note_words", memory: "srch_model_nofit", model_missing: "srch_note_model_missing", root_missing: "srch_note_root", partial: "srch_partial", stopped: "srch_stopped", engine_missing: "srch_emb_need_engine", model_mismatch: "srch_note_mismatch" }[r.note];
  if (key) out.push(t(key));
  if (["memory", "engine_missing", "model_mismatch"].includes(r.note)) out.push(t("srch_note_words"));
  const read = r.sources.filter((s) => s.read_by);
  if (read.length) out.push(fmt(t("srch_note_read"), { model: [...new Set(read.map((s) => s.read_by))].join(", "), files: [...new Set(read.map((s) => s.file))].join(", ") }));
  const scored = r.sources.filter((s) => typeof s.score === "number");
  if (scored.length) out.push(fmt(t(r.rerank === "applied" ? "srch_rr_scores" : "srch_note_scores"), { list: scored.map((s) => s.file + " " + s.score.toFixed(2)).join("; ") }));
  const checked = srchRrNotes(r);
  for (const [k, vars] of checked) out.push(fmt(t(k), vars));
  if (!r.sources.length) { if (r.rerank !== "applied") out.push(t("srch_note_nothing")); }
  else if (r.short_context) out.push(fmt(t("srch_note_short"), { n: r.sources.length }));
  return out.join(" ");
}
const searchSources = (r) => [...new Set(r.sources.map((s) => s.file))].slice(0, 20).map((name) => ({ name, size: 0, kind: "search" }));

function renderSearch() {
  const b = $("docs-btn");
  b.dataset.tip = t("tip_docs"); b.setAttribute("aria-description", t("tip_docs")); b.setAttribute("aria-label", t("srch_btn"));
  renderSearchBar();
  if (srchDlg().open) { srchSig = ""; if (SRCH) { renderJob(); renderRerank(); renderIndexes(); } renderPick(); }
}

$("docs-btn").onclick = openDocs;
$("attach-search").onclick = openDocs;
$("srch-close").onclick = () => srchDlg().close();
$("srch-choose").onclick = () => browseDocs(pickDocs);
$("srch-attach").onclick = () => { srchDlg().close(); $("file-input").click(); };
$("srch-job-x").onclick = () => post("/search/cancel").then(refreshSearch).catch(() => {});
srchDlg().addEventListener("close", () => { if (!document.activeElement || document.activeElement === document.body) focusAttach("docs-btn"); });
renderSearch();
