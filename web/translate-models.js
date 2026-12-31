// The translation models that have their own list of languages in the Translate window. Two kinds: encoder-decoder models (`seq2seq`, MADLAD-400,
// a64) and Hy-MT3 (`plain`, a70), a chat model that is asked with one short sentence, so the limits of a chat message apply to it. MADLAD-400 gets the
// plain text and the target language, sentence by sentence, so the limits of the chat context do not apply to it. TranslatePsy-AfriSLM (`pivot`, a74) is
// a chat model too, with its own languages, that only translates to or from English and must be told the source language. Pure logic, no page access;
// index.html uses it as `TrSeq`. Tests: tools/translate-models.test.js.
const TrSeq = (() => {
  // languages that only such a model offers (the others are in TR_LANGS of index.html)
  const EXTRA = [
    ["pap", "Papiamento"],
    ["rw", "Kinyarwanda"], ["ln", "Lingala"], ["lg", "Luganda"], ["ny", "Nyanja"], ["st", "Southern Sotho"], ["tn", "Tswana"], ["wo", "Wolof"], ["xh", "Xhosa"],
    ["my", "Burmese"], ["gu", "Gujarati"], ["bo", "Tibetan"], ["mn-Mong", "Traditional Mongolian"], ["yue", "Cantonese"],
    ["kk-Arab", "Arabic Kazakh"], ["ug", "Uyghur"], ["cy", "Welsh"], ["si", "Sinhala"], ["ca", "Catalan"], ["gl", "Galician"], ["sd", "Sindhi"],
    ["bg", "Bulgarian"], ["eu", "Basque"], ["as", "Assamese"], ["sr", "Serbian"], ["af", "Afrikaans"], ["or", "Odia"], ["hr", "Croatian"],
    ["lb", "Luxembourgish"], ["kn", "Kannada"], ["sk", "Slovak"], ["mt", "Maltese"], ["ml", "Malayalam"], ["sl", "Slovenian"], ["eo", "Esperanto"],
    ["sa", "Sanskrit"], ["sq", "Albanian"], ["yi", "Yiddish"], ["lo", "Lao"], ["mk", "Macedonian"], ["hy", "Armenian"], ["jv", "Javanese"],
    ["be", "Belarusian"], ["ka", "Georgian"], ["su", "Sundanese"], ["lt", "Lithuanian"], ["az", "Azerbaijani"], ["ceb", "Cebuano"],
    ["lv", "Latvian"], ["uz", "Uzbek"], ["war", "Waray"], ["et", "Estonian"], ["ky", "Kyrgyz"], ["tk", "Turkmen"], ["tg", "Tajik"], ["so", "Somali"],
    ["tt", "Tatar"], ["mg", "Malagasy"], ["nb", "Norwegian"], ["ba", "Bashkir"], ["nn", "Norwegian Nynorsk"], ["ku", "Kurdish"],
    ["kk-Cyrl", "Cyrillic Kazakh"], ["is", "Icelandic"], ["ckb", "Central Kurdish"], ["mn-Cyrl", "Cyrillic Mongolian"], ["ga", "Irish"],
    ["ps", "Pashto"], ["gd", "Scottish Gaelic"], ["ne", "Nepali"],
  ].map(([code, name]) => ({ code, name }));
  // codes that are one language for these models: they have a single tag for both
  const SAME = [["en", "en-GB"], ["pt-BR", "pt-PT"], ["es", "es-MX"]], SAME_PLAIN = [...SAME, ["fr", "fr-CA"]];
  return {
    EXTRA,
    // the languages of a selector for the chosen model; an Opus-MT model (a71) reads other languages (`src_langs`, `side` = "src") than it writes
    langs(model, base, side) {
      if (!model || !model.langs) return base;
      const has = new Set((side === "src" && model.src_langs) || model.langs || []);
      return [...base, ...EXTRA].filter((l) => has.has(l.code));
    },
    // the notes under the selectors: [{ key, code }], `code` = the language a note is about
    notes(model, src, tgt) {
      if (model.pivot) return [{ key: "tr_afri_note" }];
      if (model.plain) return [{ key: "tr_hymt_note" }];
      if (model.opus) return [{ key: "tr_opus_note" }, ...(model.opus.download < 100e6 ? [{ key: "tr_opus_tiny" }] : [])];
      const weak = (model.weak_langs || []).filter((c) => c === tgt || c === src);
      return [{ key: "tr_seq_note" }, ...weak.map((code) => ({ key: "tr_seq_weak", code }))];
    },
    sameLang(model, a, b) {
      const one = model.opus ? SAME_PLAIN : model.plain ? SAME_PLAIN : model.seq2seq ? SAME : [];
      return a === b || one.some((p) => p.includes(a) && p.includes(b));
    },
    // a74: a model that has every pair through one language (`pivot`, the codes of English) and must be told the source: the key of the text that says
    // why this pair cannot be asked, or "" when it can. `src` null = "detect": fine into another language (the text is then taken as English)
    pivotWhy(model, src, tgt) {
      const p = (model && model.pivot) || null;
      if (!p) return "";
      if (!src) return p.includes(tgt) ? "tr_afri_src" : "";
      return p.includes(src) || p.includes(tgt) ? "" : "tr_afri_pair";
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
