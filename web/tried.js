// What a model got right and wrong in the small tasks of the agent (ROADMAP 141), on its card in the Models screen.
//
// The numbers come with the catalog (`tried` in src/catalog/data.json, only real runs of `tools/agent-trials.js`); the tasks and their judge are in
// src/agent/trial.rs. A model without numbers says that nobody tried it: nothing is guessed, and never "good" without a run.

// ---- pure part
const TRIED_KINDS = ["files", "sums", "sheet", "missing", "calls"];
const TRIED_MISTAKES = ["invented_numbers", "invented_fact", "wrong_sum", "wrong_data", "other_name", "empty_file", "no_file", "no_tool", "bad_calls", "gave_up"];
/** What the card says: the key of the first sentence, the numbers, the mistake and the kinds that were counted. */
function triedView(tried) {
  const kinds = tried ? TRIED_KINDS.filter((k) => Array.isArray(tried[k]) && tried[k][1] > 0).map((k) => ({ key: "tried_k_" + k, right: tried[k][0], total: tried[k][1] })) : [];
  if (!kinds.length) return { line: "tried_none", right: 0, total: 0, mistake: "", kinds: [] };
  const sum = (f) => kinds.reduce((n, k) => n + k[f], 0), right = sum("right"), total = sum("total"), part = right / total;
  // "good" asks for every kind too: a model that never gets a sum right is not good with files because the rest went well
  const good = part >= 0.85 && kinds.every((k) => k.right * 2 > k.total);
  return { line: good ? "tried_good" : part >= 0.5 ? "tried_some" : "tried_bad", right, total, mistake: TRIED_MISTAKES.includes(tried.mistake) ? "tried_m_" + tried.mistake : "", kinds };
}

// ---- screen
/** Only for the models that chat: the tasks are asked in a conversation. */
function triedBox(e) {
  if (e.embedding || e.translation || NOT_CHAT.includes(e.id)) return null;
  const v = triedView(e.tried);
  if (!v.kinds.length) return h("div", { class: "hint tried" }, t("tried_none"));
  return h("div", { class: "hint tried" }, fmt(t(v.line), v), v.mistake ? " " + t(v.mistake) : "",
    h("details", {}, h("summary", {}, t("tried_more")),
      h("ul", {}, ...v.kinds.map((k) => h("li", {}, fmt(t(k.key), k)))),
      h("p", {}, fmt(t("tried_when"), { runs: e.tried.runs, date: e.tried.date, set: e.tried.set }))));
}

if (typeof module !== "undefined") module.exports = { TRIED_KINDS, TRIED_MISTAKES, triedView };
