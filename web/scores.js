// Independent scores of catalog files, shown under the memory verdict of a model (Models screen).
//
// Source: the Local LLM Leaderboard of Hugging Face (Space OpenEvals/local-llm-leaderboard, index.json), read on the date in SCORES_READ. It measures ONE
// thing: agents that write code and use a terminal (half DeepSWE, half Terminal-Bench 2.1, 0 to 100), served by llama.cpp with a 262k context. It says
// nothing about conversation, translation, other languages or speed, and the text on the screen says so.
//
// Rules: a row is here only when the ranked FILE is the one of our catalog (same publisher, same quantization): another quantization of the same model can
// score 5 instead of 60. The interval is shown because most differences between good models are inside it. A model without a row shows nothing: no score is
// ever guessed from a relative. Nothing is fetched: the numbers are copied by hand, with the date.

// ---- pure part
const SCORES_READ = "2026-12-26";
const SCORES_URL = "https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard";
// catalog id: [score, low end, high end of the 95% interval]
const SCORES = {
  "deepseek-v4.1-flash-iq1s": [77.45, 72.4, 82.4],
  "muse-glimmer-1.5-30b-iq3s": [72.85, 66.5, 78.8],
  "muse-glimmer-1.5-30b-iq2xs": [71.4, 64.9, 77.5],
  "qwen3.8-flash-next": [67.95, 63, 73],
  "qwen4-35b-a3b-iq1s": [39.3, 32.7, 46.3],
  "nanbeige4.3-3b": [25.2, 19.6, 31.3],
  "lfm3-1.7b-q8": [5.7, 2.3, 9.4],
  "lfm3-1.7b": [2.35, 0, 5.1],
};
/** The numbers of a model as the text needs them (whole numbers: the interval is several points wide), or null. */
function scoreOf(id) {
  const s = Object.prototype.hasOwnProperty.call(SCORES, id || "") ? SCORES[id] : null;
  return s && { score: Math.round(s[0]), low: Math.round(s[1]), high: Math.round(s[2]), date: SCORES_READ };
}

// ---- screen
function scoreBox(id) {
  const s = scoreOf(id);
  if (!s) return null;
  return h("div", { class: "hint score" }, fmt(t("score_line"), s) + " " + t("score_what") + " ",
    h("a", { href: SCORES_URL, target: "_blank", rel: "noopener noreferrer" }, t("score_source")));
}

if (typeof module !== "undefined") module.exports = { SCORES, SCORES_READ, SCORES_URL, scoreOf };
