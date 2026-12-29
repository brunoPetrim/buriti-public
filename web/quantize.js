// "Make a model smaller": the pure part of the window of the Models tab (A33-UI). Everything here is a plain function with no access to
// the page, so tools/quantize-ui.test.js runs it in node (module.exports at the end). The window itself (renderQz, openQuant, the importance
// matrix panel) stays in index.html because it uses the page helpers (h, t, fmt, api, post, announce).
//
// The server speaks the format of an override as one string: "output=Q8_0", or "name:blk.0.ffn_down=Q6_K" for a tensor-name part. A list of
// them travels as a comma list in the query of GET /api/quantize/estimates and as an array in POST /api/quantize/start.

// the targets the quantizer knows by name (Contract A of round a33); anything else goes as "name:<part of the tensor name>"
const QZ_TARGETS = ["output", "token_embd", "attn_v", "attn_k", "attn_q", "attn_output", "ffn_down", "ffn_up", "ffn_gate"];
// the types offered for one tensor; the quantizer refuses (err_quant_*) one it cannot produce, and the window shows that error
const QZ_OV_TYPES = ["F16", "Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_0", "IQ4_NL", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"];// the formats that give poor results without an importance matrix (Q2 and Q3 mixes, every IQ format)
const QZ_LOWBIT = /^(Q2_K|Q3_K|IQ)/;

// "target=TYPE" for the server, or "" when what was typed cannot be sent. target: one of QZ_TARGETS or "name:"; name: the part of the tensor name.
function qzOvString(target, name, to) {
  const ty = String(to || "").trim();
  if (!ty || /[=,\s]/.test(ty)) return "";
  if (target === "name:") {
    const n = String(name || "").trim();
    if (!n || /[=,\s]/.test(n)) return "";
    return "name:" + n + "=" + ty;
  }
  return QZ_TARGETS.indexOf(target) >= 0 ? target + "=" + ty : "";
}

// the overrides to send: the chosen presets in the order the server listed them, then the free lines (a free line comes last, so
// it is the one that is read last), without repeating a string
function qzCollect(presets, chosenIds, custom, planMark) {
  const out = [];
  const add = (s) => { if (s && out.indexOf(s) < 0) out.push(s); };
  add(planMark); // the plan by measured error comes first: the server puts its choices before the others, so the explicit lines win
  for (const p of presets || []) if ((chosenIds || []).indexOf(p.id) >= 0) for (const o of p.overrides || []) add(o);
  for (const c of custom || []) add(c);
  return out;
}

// the address of the estimates route for one model and one list of overrides
function qzEstimatesUrl(m, overrides) {
  const base = "/quantize/estimates?" + (m.path ? "path=" + encodeURIComponent(m.path) : "model=" + encodeURIComponent(m.name));
  return overrides && overrides.length ? base + "&overrides=" + encodeURIComponent(overrides.join(",")) : base;
}

// the body of POST /api/quantize/start
function qzStartBody(m, type, allowRequantize, overrides, imatrix) {
  return { ...(m.path ? { path: m.path } : { model: m.name }), type, allow_requantize: !!allowRequantize, overrides: overrides || [], imatrix: imatrix || "" };
}

// the body of POST /api/imatrix/start; `text` is the optional absolute path of a .txt chosen with the file browser
function qzImatrixBody(m, chunks, ctx, text) {
  const b = { ...(m.path ? { path: m.path } : { model: m.name }), chunks: qzClamp(chunks, 1, 400, 40), ctx: qzClamp(ctx, 64, 2048, 512) };
  if (text) b.text_path = text;
  return b;
}
function qzClamp(v, lo, hi, dflt) {
  const n = Math.round(Number(v));
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : dflt;
}

// A fresh answer of the estimates route replaces the old one; the chosen format stays chosen when it is still offered and still has
// something to convert, otherwise the first format that has (Q4_K_M first). Returns { est, sel }.
function qzApplyEstimate(cur, fresh, sel) {
  const types = (fresh && fresh.types) || [];
  const ok = (n) => types.some((x) => x.type === n && !x.nothing_to_do);
  if (sel && ok(sel)) return { est: fresh, sel };
  const pick = types.find((x) => x.type === "Q4_K_M" && !x.nothing_to_do) || types.find((x) => !x.nothing_to_do);
  return { est: fresh, sel: pick ? pick.type : null };
}

// The answers of the estimates route can come back in another order than they were asked (the options changed while one was on its way):
// only the answer of the last request counts.
function qzIsStale(requestId, currentId) {
  return requestId !== currentId;
}

// a function that waits `ms` after the LAST call before it runs (the timers are injected so the test needs no clock)
function qzDebounce(fn, ms, setT, clearT) {
  const st = setT || setTimeout, cl = clearT || clearTimeout;
  let id = null;
  const f = (...a) => { if (id !== null) cl(id); id = st(() => { id = null; fn(...a); }, ms); };
  f.cancel = () => { if (id !== null) { cl(id); id = null; } };
  return f;
}

// "about 4.8 bits" (the text of the server) -> "4.8"; "" when there is no number
function qzBitsNumber(text) {
  const m = /(\d+(?:\.\d+)?)/.exec(String(text || ""));
  return m ? m[1] : "";
}

// whether the chosen format needs the warning "no importance matrix"
function qzLowBitWarn(type, imatrix) {
  return QZ_LOWBIT.test(String(type || "")) && !imatrix;
}

// whether the chosen format (an entry of the estimates) still lacks the importance matrix it needs: Start stays off until one is chosen
// (the server would refuse with err_quant_needs_imatrix after the click)
function qzNeedsMatrix(x, imatrix) {
  return !!x && x.needs_imatrix === true && !imatrix;
}

// the targets of a model FOLDER conversion that can be offered: the server has no matrix for a folder (err_convert_needs_imatrix), so a
// type that needs one is never offered there. `want` is the list of target names, `types` the entries of /api/convert/estimates.
function qzConvertOffered(want, types) {
  return (want || []).filter((n) => { const x = (types || []).find((y) => y.type === n); return !(x && x.needs_imatrix === true); });
}

// the interface text of a model that was made in Buriti: what the server read in the header of the file (quantize::Provenance, or null)
function qzBadgeParts(q) {
  if (!q || typeof q !== "object" || !q.qtype) return null;
  const s = (v) => String(v == null ? "" : v).slice(0, 200);
  return { type: s(q.qtype), from: s(q.from), imatrix: s(q.imatrix), overrides: s(q.overrides).split(",").map((x) => x.trim()).filter(Boolean), requantized: q.requantized === true, by: s(q.by) };
}
// `t` and `fmt` are the page's own; the keys are qz_badge, qz_badge_im, qz_badge_ov, qz_badge_re
function qzBadgeText(q, t, fmt) {
  const p = qzBadgeParts(q);
  if (!p) return "";
  let s = fmt(t("qz_badge"), { type: p.type, from: p.from });
  if (p.imatrix) s += " · " + fmt(t("qz_badge_im"), { name: p.imatrix });
  if (p.overrides.length) s += " · " + fmt(t("qz_badge_ov"), { list: p.overrides.join(", ") });
  if (p.requantized) s += " · " + t("qz_badge_re");
  return s;
}

// the text of a model made by "Join into one file" (what the server read in the header of the file, or null)
function qzJoinedText(j, t, fmt) {
  if (!j || typeof j !== "object" || !j.base) return "";
  const s = (v) => String(v == null ? "" : v).slice(0, 200);
  return fmt(t("qz_joined"), { base: s(j.base), adapters: s(j.adapters) });
}

// ---- the plan by measured error (A55-QUANT, P16): the server measures the tensors for a size target and answers with an id; the window then
// sends "plan_id=<id>" inside the overrides (qzCollect), and the server swaps it for the per-tensor choices.

// the size target typed by the user (bits per weight, 1.5 to 16) -> a number with one decimal, or null when it cannot be sent
function qzPlanBpw(v) {
  const n = Number(String(v == null ? "" : v).trim().replace(",", "."));
  if (!Number.isFinite(n) || n < 1.5 || n > 16) return null;
  return Math.round(n * 10) / 10;
}

// the address of the plan route for one model, one target and the chosen importance matrix ("" = none)
function qzPlanUrl(m, bpw, imatrix) {
  const base = "/quantize/errplan?" + (m.path ? "path=" + encodeURIComponent(m.path) : "model=" + encodeURIComponent(m.name)) + "&bpw=" + encodeURIComponent(String(bpw));
  return imatrix ? base + "&imatrix=" + encodeURIComponent(imatrix) : base;
}

// the entry of the override list that stands for a plan ("" when the id is not what the server makes: 16 lowercase hex digits)
function qzPlanMark(id) {
  return /^[0-9a-f]{16}$/.test(String(id || "")) ? "plan_id=" + id : "";
}

// "Q4_K x 120, Q6_K x 30" from the summary of the plan route (the formats in the order the server gave them)
function qzPlanFormats(sum) {
  return ((sum && sum.formats) || []).map((f) => String(f.type) + " \u00d7 " + Number(f.tensors || 0)).join(", ");
}

if (typeof module !== "undefined" && module.exports) module.exports = { qzPlanBpw, qzPlanUrl, qzPlanMark, qzPlanFormats, QZ_TARGETS, QZ_OV_TYPES, QZ_LOWBIT, qzOvString, qzCollect, qzEstimatesUrl, qzStartBody, qzImatrixBody, qzClamp, qzApplyEstimate, qzIsStale, qzDebounce, qzBitsNumber, qzLowBitWarn, qzNeedsMatrix, qzConvertOffered, qzBadgeParts, qzBadgeText, qzJoinedText };
