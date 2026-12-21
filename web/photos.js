// Find photos by a description (ROADMAP 26): a card inside the "My documents" dialog. The pictures are ranked by a CLIP
// model that runs on this computer; the number next to each one says how close it is, and nothing is cut off.
let PHO = null; // last answer of GET /api/photos
let phoSig = "", phoSaid = "", phoUrls = [];

// ---- pure part: tested by tools/photos.test.js
const phoState = (s, dl) => (!s ? "loading" : !s.model.installed ? (dl && dl.state === "running" ? "downloading" : "nomodel") : s.job.running ? "indexing" : s.album ? "ready" : "noalbum");
const phoScore = (n) => Number(n).toFixed(3);
// ---- end of pure part

async function phoRefresh() {
  try { PHO = await (await api("/photos")).json(); } catch (e) { return; } // another device of the network: the card stays hidden
  phoRender();
}
function phoSay(text) { const m = $("pho-msg"); if (m) m.textContent = text; announce(text); }
const phoFail = (e) => phoSay(tm(e.message));

function phoRender() {
  const box = $("photos-box");
  if (!PHO) return;
  box.hidden = false;
  const m = PHO.model, dl = DL[m.id] || DL[m.job], state = phoState(PHO, dl);
  const sig = LANG + JSON.stringify([state, PHO.album, PHO.job, dl && [dl.state, dl.done]]);
  if (sig === phoSig) return;
  phoSig = sig;
  const focused = document.activeElement && box.contains(document.activeElement) ? document.activeElement.id : null;
  const typed = $("pho-q") ? $("pho-q").value : "";
  const btn = (id, label, onclick) => h("button", { type: "button", id, class: "btn sm sec", onclick }, label);
  const parts = [h("h3", { id: "photos-h" }, t("photos_title")), h("p", { class: "hint" }, t("photos_intro")),
    h("p", { class: "hint" }, m.name + " (" + (m.size / 1e6).toFixed(0) + " MB, " + m.license + "). " + t("photos_experimental")),
    typeof licenceBox === "function" ? licenceBox(m.license, m.id, m.license_url) : null];
  if (state === "nomodel") parts.push(btn("pho-dl", t("photos_download"), () => post("/photos/download").then(pollDownloads).then(phoRefresh).catch(phoFail)));
  if (state === "downloading") parts.push(h("p", { class: "hint" }, fmt(t("photos_downloading"), { percent: Math.round((100 * (dl.done || 0)) / m.size) })));
  if (state === "indexing") parts.push(h("p", { class: "hint" }, fmt(t("photos_indexing"), { done: PHO.job.done, total: PHO.job.total })), btn("pho-stop", t("cancel"), () => post("/photos/cancel").catch(phoFail)));
  if (state === "noalbum" || state === "ready") parts.push(btn("pho-pick", t("photos_choose"), () => browseDocs((path) => post("/photos/index", { path }).then(phoRefresh).catch(phoFail))));
  if (state === "ready") {
    parts.push(h("p", { class: "hint" }, fmt(t("photos_album"), { n: PHO.album.files, path: PHO.album.path })),
      PHO.album.failed ? h("p", { class: "hint" }, fmt(t("photos_failed"), { n: PHO.album.failed })) : null,
      h("form", { class: "row", onsubmit: (e) => { e.preventDefault(); phoSearch(); } }, h("label", { for: "pho-q" }, t("photos_query")), h("input", { type: "text", id: "pho-q", maxlength: "400" }), h("button", { type: "submit", class: "btn sm" }, t("photos_search"))),
      h("p", { class: "hint" }, t("photos_nocut")), h("ol", { id: "pho-results" }),
      btn("pho-forget", t("photos_forget"), () => api("/photos/index", { method: "DELETE" }).then(phoRefresh).catch(phoFail)));
  }
  if (PHO.job.error) parts.push(h("p", { class: "hint", style: "color:var(--err)" }, tm(PHO.job.error)));
  parts.push(h("p", { class: "hint", id: "pho-msg" }));
  box.replaceChildren(...parts.filter(Boolean));
  if ($("pho-q")) $("pho-q").value = typed;
  if (focused && $(focused)) $(focused).focus();
  // said once when the indexing ends, not at every second of progress
  if (phoSaid === "indexing" && state === "ready") phoSay(t("photos_ready"));
  phoSaid = state;
}

async function phoSearch() {
  const text = $("pho-q").value.trim();
  if (!text) return;
  phoSay(t("srch_searching"));
  try {
    const r = await (await post("/photos/query", { text })).json();
    phoUrls.forEach((u) => URL.revokeObjectURL(u));
    phoUrls = [];
    $("pho-results").replaceChildren(...r.results.map((x) => {
      const img = h("img", { alt: x.file, width: "96", height: "96", style: "object-fit:cover" });
      post("/photos/thumb", { file: x.file }).then((res) => res.blob()).then((b) => { img.src = URL.createObjectURL(b); phoUrls.push(img.src); }).catch(() => {});
      return h("li", {}, img, " ", h("span", { style: "overflow-wrap:anywhere" }, x.file), " ", h("span", { class: "hint" }, fmt(t("photos_score"), { score: phoScore(x.score) })));
    }));
    phoSay(fmt(t("photos_results"), { n: r.results.length, total: r.total }));
  } catch (e) { phoFail(e); }
}

if (typeof document !== "undefined") {
  $("docs-btn").addEventListener("click", phoRefresh);
  $("attach-search").addEventListener("click", phoRefresh);
  setInterval(() => {
    if (!PHO || !$("srchdlg").open) return;
    if (PHO.job.running || DL[PHO.model.job] || DL[PHO.model.id]) phoRefresh();
  }, 1000);
}
