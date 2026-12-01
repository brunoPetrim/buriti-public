// Search in the user's own documents (D104): the "My documents" dialog (attach or point to a path, with the difference
// explained), the list of indexes, and the passages added to a question. Loaded after the page script and uses its helpers.
let SEARCH = null; // {id, path} of the index answering the questions, or null
let SRCH_N = "0"; // passages per question; "0" = automatic
let SRCH = null; // last answer of GET /api/search
let SRCH_PICK = null; // last answer of POST /api/search/inspect
let srchSig = "", srchJobSaid = "";
try { SEARCH = JSON.parse(sessionStorage.getItem("buriti-search") || "null"); SRCH_N = localStorage.getItem("buriti-search-n") || "0"; } catch {}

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
  const sig = LANG + "|" + (SEARCH ? SEARCH.id + SEARCH.path : "") + "|" + SRCH_N;
  if (bar.dataset.sig === sig) return;
  bar.dataset.sig = sig;
  bar.hidden = !SEARCH;
  if (!SEARCH) return bar.replaceChildren();
  const sel = h("select", { id: "srch-n" }, ["0", "2", "4", "8", "16"].map((v) => h("option", { value: v }, v === "0" ? t("srch_n_auto") : v)));
  sel.value = SRCH_N;
  sel.onchange = () => { SRCH_N = sel.value; try { localStorage.setItem("buriti-search-n", SRCH_N); } catch {} };
  bar.replaceChildren(ico("folder", 16), h("span", { class: "where" }, fmt(t("srch_active"), { path: SEARCH.path })),
    h("label", { for: "srch-n" }, t("srch_n_label")), sel,
    h("button", { type: "button", class: "btn sec sm", onclick: () => { srchSet(null); $("docs-btn").focus(); } }, t("srch_off")));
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
  renderJob(); renderIndexes();
}
setInterval(() => {
  if (!$("srchdlg") || !srchDlg().open || !SRCH) return;
  const downloading = SRCH.embedder && DL[SRCH.embedder.catalog_id];
  if ((SRCH.job && SRCH.job.state === "running") || (downloading && !SRCH.embedder.installed)) refreshSearch().then(() => SRCH_PICK && renderPick());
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

function renderIndexes() {
  const box = $("srch-list");
  const sig = LANG + "|" + JSON.stringify([SRCH.indexes, SRCH.damaged, SEARCH && SEARCH.id, SRCH.job && SRCH.job.state]);
  if (sig === srchSig) return;
  srchSig = sig;
  const busy = SRCH.job && SRCH.job.state === "running";
  const rows = SRCH.indexes.map((x) => h("li", { class: "card" },
    h("code", {}, x.path),
    h("div", { class: "hint" }, [fmt(t("srch_info"), { files: srchNum(x.files), passages: srchNum(x.passages) }), t(x.model ? "srch_by_meaning" : "srch_by_words"), new Date(x.updated * 1000).toLocaleString(LANG)].join(" · ")),
    x.partial ? h("div", { class: "hint" }, t("srch_stopped")) : x.without_vector ? h("div", { class: "hint" }, t("srch_partial")) : null,
    x.failed ? h("details", { class: "hint" }, h("summary", {}, fmt(t("srch_failed"), { n: srchNum(x.failed) })), h("ul", {}, x.problems.map(([f, e]) => h("li", {}, h("code", {}, f), " ", tm(e))))) : null,
    h("div", { class: "row" },
      h("button", { type: "button", class: "btn sm", "aria-label": t("srch_use") + ": " + x.path, onclick: () => useIndex(x) }, t("srch_use")),
      h("button", Object.assign({ type: "button", class: "btn sec sm", "aria-label": t("srch_update") + ": " + x.path, onclick: () => updateIndex(x.id, true) }, busy ? { "aria-disabled": "true" } : {}), t("srch_update")),
      h("button", { type: "button", class: "btn sec sm", "aria-label": t("srch_delete") + ": " + x.path, onclick: () => deleteIndex(x.id) }, t("srch_delete")))));
  for (const id of SRCH.damaged) rows.push(h("li", { class: "card warn" }, t("err_search_damaged"), " ",
    h("button", { type: "button", class: "btn sec sm", onclick: () => deleteIndex(id) }, t("srch_delete"))));
  box.replaceChildren(...(rows.length ? rows : [h("li", { class: "hint" }, t("srch_list_empty"))]));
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
  const a = p.advice, e = (SRCH && SRCH.embedder) || p.embedder;
  const mb = (e.download_bytes / 1e6).toFixed(0) + " MB";
  const dl = DL[e.catalog_id];
  const sig = LANG + JSON.stringify([p, e, dl && [dl.state, dl.done]]);
  if (box.dataset.sig === sig && !box.hidden) return;
  box.dataset.sig = sig; box.hidden = false;
  const focused = document.activeElement && box.contains(document.activeElement) ? document.activeElement.id : null;
  const left = p.unsupported + p.too_big + p.links + p.too_deep;
  const words = h("input", { type: "checkbox", id: "srch-words" });
  words.checked = !!($("srch-words") && $("srch-words").checked);
  const mark = (way) => (a.recommended === way ? " (" + t("srch_rec") + ")" : "");
  const button = (id, way, ok, label, onclick) => h("button", Object.assign({ type: "button", id, class: a.recommended === way ? "btn" : "btn sec", onclick: ok ? onclick : () => announce(t("srch_why_" + a.reason)) }, ok ? {} : { "aria-disabled": "true" }), label + mark(way));
  const meaning = e.installed && e.fits;
  box.replaceChildren(...[ // absent lines are null: replaceChildren would print the word
    h("code", {}, p.path),
    h("div", { class: "hint" }, fmt(t("srch_found"), { files: srchNum(p.files), size: fmtSize(p.bytes) })),
    p.tokens != null ? h("div", { class: "hint" }, fmt(t("srch_tokens"), { tokens: srchNum(p.tokens), ctx: srchNum(p.ctx_size) })) : null,
    h("div", { class: "hint" }, fmt(t("srch_machine"), { ram: (p.machine.ram_mb / 1024).toFixed(1), threads: p.machine.threads })),
    left ? h("div", { class: "hint" }, fmt(t("srch_skipped"), { n: srchNum(left) })) : null,
    h("p", {}, h("strong", {}, t("srch_why_" + a.reason))),
    a.context_needed ? h("div", { class: "hint" }, fmt(t("srch_raise"), { n: srchNum(a.context_needed) })) : null,
    h("div", { class: "hint" }, t(meaning ? "srch_mode_meaning" : "srch_mode_words")),
    !e.installed ? h("div", { class: "hint" }, fmt(t("srch_model_none"), { size: mb }), " ",
      dl && dl.state === "running" ? dlBox(e.catalog_id) : h("button", { type: "button", id: "srch-dl", class: "btn sec sm", onclick: () => post("/catalog/download", { id: e.catalog_id }).then(pollDownloads).then(refreshSearch).then(renderPick).catch((x) => alert(tm(x.message))) }, t("srch_model_dl")),
      dl && dl.state === "error" ? dlBox(e.catalog_id) : null) : null,
    e.installed && !e.fits ? h("div", { class: "hint" }, t("srch_model_nofit")) : null,
    meaning ? h("label", { class: "check" }, words, " ", t("srch_words_only")) : null,
    h("div", { class: "row" },
      p.is_dir ? null : button("srch-do-attach", "attach", a.attach_ok, t("srch_attach_now"), () => attachPath(p.path)),
      button("srch-do-index", "search", a.search_ok, t("srch_index_now"), () => indexPath(p.path)),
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
    await post("/search/index", { path, words_only: words });
    SRCH_PICK = null; renderPick(); await refreshSearch(); $("srch-job-x").focus();
  } catch (e) { $("srch-pick-err").textContent = tm(e.message); announce(tm(e.message)); }
}

// ---------- a question: the passages that go before it
async function srchQuery(question, used) {
  const body = { question, used_tokens: used, passages: +SRCH_N };
  return (await post("/search/" + SEARCH.id + "/query", body)).json();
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
  say(t("srch_searching"));
  const id = SEARCH.id;
  let r = await srchQuery(question, used);
  if (r.stale) {
    say(t("srch_updating"));
    try {
      await post("/search/" + id + "/update", { verify: false });
      if (await srchWait(id)) r = await srchQuery(question, used);
    } catch (e) { console.warn(e); } // the answer still comes from the last index
  }
  return r;
}
// notes shown under the answer
function searchNotes(r) {
  const out = [];
  const key = { words_chosen: "srch_note_words", no_model: "srch_note_words", memory: "srch_model_nofit", model_missing: "srch_note_model_missing", root_missing: "srch_note_root", partial: "srch_partial", stopped: "srch_stopped" }[r.note];
  if (key) out.push(t(key));
  if (r.note === "memory") out.push(t("srch_note_words"));
  if (!r.sources.length) out.push(t("srch_note_nothing"));
  else if (r.short_context) out.push(fmt(t("srch_note_short"), { n: r.sources.length }));
  return out.join(" ");
}
const searchSources = (r) => [...new Set(r.sources.map((s) => s.file))].slice(0, 20).map((name) => ({ name, size: 0, kind: "search" }));

function renderSearch() {
  const b = $("docs-btn");
  b.dataset.tip = t("tip_docs"); b.setAttribute("aria-description", t("tip_docs")); b.setAttribute("aria-label", t("srch_btn"));
  renderSearchBar();
  if (srchDlg().open) { srchSig = ""; if (SRCH) { renderJob(); renderIndexes(); } renderPick(); }
}

$("docs-btn").onclick = openDocs;
$("attach-search").onclick = openDocs;
$("srch-close").onclick = () => srchDlg().close();
$("srch-choose").onclick = () => browseDocs(pickDocs);
$("srch-attach").onclick = () => { srchDlg().close(); $("file-input").click(); };
$("srch-job-x").onclick = () => post("/search/cancel").then(refreshSearch).catch(() => {});
srchDlg().addEventListener("close", () => { if (!document.activeElement || document.activeElement === document.body) $("docs-btn").focus(); });
renderSearch();
