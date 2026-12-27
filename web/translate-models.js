// The second kind of translation model in the Translate window (a64): encoder-decoder models made only for translation (MADLAD-400). They get the
// plain text and the target language, sentence by sentence, so the limits of the chat context do not apply to them. Pure logic, no page access;
// index.html uses it as `TrSeq`. Tests: tools/translate-models.test.js.
const TrSeq = (() => {
  // languages that only such a model offers (the others are in TR_LANGS of index.html)
  const EXTRA = [{ code: "pap", name: "Papiamento" }];
  // codes that are one language for these models: they have a single tag for both
  const SAME = [["en", "en-GB"], ["pt-BR", "pt-PT"], ["es", "es-MX"]];
  return {
    EXTRA,
    // the languages of the two selectors for the chosen model
    langs(model, base) {
      if (!model || !model.seq2seq) return base;
      const has = new Set(model.langs || []);
      return [...base, ...EXTRA].filter((l) => has.has(l.code));
    },
    // the notes under the selectors: [{ key, code }], `code` = the language a note is about
    notes(model, src, tgt) {
      const weak = (model.weak_langs || []).filter((c) => c === tgt || c === src);
      return [{ key: "tr_seq_note" }, ...weak.map((code) => ({ key: "tr_seq_weak", code }))];
    },
    sameLang(model, a, b) {
      return a === b || (!!model.seq2seq && SAME.some((p) => p.includes(a) && p.includes(b)));
    },
    // the progress line, or null when there is nothing to count (one sentence)
    progress(p) {
      if (!p || !(p.total > 1)) return null;
      return { n: Math.min(p.done + 1, p.total), total: p.total };
    },
    // a card or a suggestion of the catalog whose only use is the Translate window
    onlyTranslates: (e) => !!(e && e.translation && e.embedding),
  };
})();
if (typeof module !== "undefined" && module.exports) module.exports = TrSeq;
