// Files that programs sent to /v1/files (a70, ROADMAP 134): the list in Settings, with a delete button for each file and one for all.
// GET/DELETE /api/files-store (session token, owner only); the key of /v1 is not needed here. A row is kept while its file is there, so the
// keyboard focus stays where it was when the list is read again. All DOM is built with h().
(function () {
  "use strict";
  // ---------- pure helpers (checked by tools/api-files.test.js)
  // the rows to take away and the new list in order, from the ids on the screen and the files of the server
  function changes(ids, files) {
    const now = files.map((f) => f.id);
    return { gone: ids.filter((i) => !now.includes(i)), fresh: files.filter((f) => !ids.includes(f.id)) };
  }
  // the row that gets the focus after `id` is deleted: the next one, else the one before, else null
  function neighbour(ids, id) {
    const i = ids.indexOf(id);
    return i < 0 ? null : ids[i + 1] || ids[i - 1] || null;
  }
  const unreadable = (d) => Math.max(0, d.count - d.files.length);
  const pure = { changes, neighbour, unreadable };
  if (typeof window !== "undefined") window.apifPure = pure;

  const box = typeof document !== "undefined" && document.getElementById("apif");
  if (!box) return;
  if (!["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) { box.hidden = true; return; }

  const R = {}, ROWS = new Map(); // id -> { f, li, line, del }
  let DATA = null, BUSY = false;
  const day = (s) => new Date(s * 1000).toLocaleDateString(LANG);

  function texts(r) {
    r.line.textContent = fmt(t("apif_line"), { size: fmtSize(r.f.bytes), sent: day(r.f.sent), end: day(r.f.ends) });
    r.del.textContent = t("apif_delete");
    r.del.setAttribute("aria-label", fmt(t("apif_delete_aria"), { name: r.f.name }));
  }

  function row(f) {
    const r = { f, line: h("span", { class: "hint" }), del: h("button", { type: "button", class: "btn sec sm" }) };
    r.del.onclick = () => remove(f);
    r.li = h("li", {}, h("span", { class: "nm" }, f.name), r.line, r.del);
    texts(r);
    return r;
  }

  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };

  function paint() {
    if (!DATA) return;
    const c = changes([...ROWS.keys()], DATA.files);
    for (const id of c.gone) { ROWS.get(id).li.remove(); ROWS.delete(id); }
    // the server gives the newest first, and a file never changes its place: the new ones go on top
    for (const f of c.fresh.reverse()) { const r = row(f); ROWS.set(f.id, r); R.list.prepend(r.li); }
    put(R.used, fmt(t("apif_used"), { n: DATA.count, max_n: DATA.max_count, size: fmtSize(DATA.bytes), max: fmtSize(DATA.max_bytes) }));
    const u = unreadable(DATA);
    put(R.note, u ? fmt(t("apif_unreadable"), { n: u }) : DATA.count ? "" : t("apif_none"));
    R.note.hidden = !R.note.textContent;
    R.list.hidden = !DATA.files.length;
    R.all.hidden = !DATA.count;
  }

  async function load() {
    if (BUSY) return;
    try { DATA = await (await api("/files-store")).json(); put(R.err, ""); } catch (e) { put(R.err, tm(e.message)); return; }
    paint();
  }

  async function send(path, done, focus) {
    if (BUSY) return;
    BUSY = true;
    put(R.err, "");
    try {
      DATA = await (await api("/files-store" + path, { method: "DELETE" })).json();
      paint();
      announce(done);
      focus();
    } catch (e) {
      R.err.textContent = tm(e.message); // role=alert reads it
      BUSY = false;
      const said = R.err.textContent;
      await load(); // the file may be gone already
      put(R.err, said);
    } finally { BUSY = false; }
  }

  function remove(f) {
    if (!confirm(fmt(t("apif_delete_confirm"), { name: f.name }))) return;
    const ids = DATA.files.map((x) => x.id), next = neighbour(ids, f.id);
    return send("/" + encodeURIComponent(f.id), fmt(t("apif_deleted"), { name: f.name }), () => (ROWS.has(next) ? ROWS.get(next).del : R.title).focus());
  }

  function removeAll() {
    if (!confirm(fmt(t("apif_delete_all_confirm"), { n: DATA.count }))) return;
    return send("", t("apif_deleted_all"), () => R.title.focus());
  }

  function relang() {
    R.title.textContent = t("apif_title"); R.intro.textContent = t("apif_intro"); R.all.textContent = t("apif_delete_all");
    for (const r of ROWS.values()) texts(r);
    paint();
  }

  R.title = h("h3", { id: "apif-t", tabindex: "-1" });
  R.intro = h("p", { class: "hint" });
  R.used = h("p", { class: "hint" });
  R.note = h("p", { class: "hint", hidden: "" });
  R.list = h("ul", { class: "mylist", "aria-labelledby": "apif-t", hidden: "" });
  R.all = h("button", { type: "button", class: "btn sec sm", id: "apif-all", hidden: "" });
  R.all.onclick = removeAll;
  R.err = h("p", { class: "hint", id: "apif-err", role: "alert" });
  box.replaceChildren(R.title, R.intro, R.used, R.note, R.list, R.all, R.err);
  relang();
  load();
  window.apifRefresh = load;
  window.apifRelang = relang;
})();
