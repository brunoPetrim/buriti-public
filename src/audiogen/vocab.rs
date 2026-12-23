//! The phoneme vocabulary of the Kitten / Kokoro / Canora family: `vocab.json`, a flat object `{symbol: id}` whose keys are
//! single characters (178 ids, 119 or 120 used by Kitten).
//!
//! Conventions copied from the vendor's `model.py` and `frontend/__init__.py` (read as text): the input of the graph is
//! `[0] + ids + [10] + [0]` (10 is the id of the ellipsis), a character that is not in the vocabulary is DROPPED (the
//! vendor reports it; here it is counted), and `(` `)` become `,` when the vocabulary has no symbol for them.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Padding id, at the start and at the end of every input.
pub(crate) const PAD_ID: i64 = 0;
/// Id of the end symbol (the ellipsis) that closes the phonemes before the last padding id.
pub(crate) const END_ID: i64 = 10;

/// What `Vocab::encode` returns: the ids of the graph input and what was left out.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Encoded {
    /// `[PAD] + ids + [END, PAD]`.
    pub ids: Vec<i64>,
    /// The distinct characters that are not in the vocabulary, in character order.
    pub dropped: Vec<char>,
    /// How many characters were dropped (with repeats).
    pub dropped_count: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct Vocab {
    ids: HashMap<char, i64>,
    /// the id written before the last padding id; `None` for the models that have none (Canora: `[0] + ids + [0]`)
    end: Option<i64>,
}

impl Vocab {
    /// Reads the JSON text of `vocab.json`. A key of more than one character, a negative or huge id, or an empty object is refused.
    pub(crate) fn from_json(text: &str) -> Result<Vocab, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("vocab.json is not valid JSON: {e}"))?;
        let obj = v.as_object().ok_or("vocab.json must be a JSON object of symbol to id")?;
        if obj.is_empty() || obj.len() > 4096 {
            return Err(format!("vocab.json has {} symbols, expected 1 to 4096", obj.len()));
        }
        let mut ids = HashMap::with_capacity(obj.len());
        for (k, val) in obj {
            let mut it = k.chars();
            let c = it.next().ok_or("vocab.json has an empty symbol")?;
            if it.next().is_some() {
                return Err(format!("the vocabulary symbol {k:?} has more than one character"));
            }
            let id = val.as_i64().filter(|i| (0..=65535).contains(i)).ok_or_else(|| format!("the id of the symbol {k:?} is not a whole number from 0 to 65535"))?;
            ids.insert(c, id);
        }
        Ok(Vocab { ids, end: Some(END_ID) })
    }

    /// The vocabulary of a `config.json` that carries it under `"vocab"` (Canora, Kokoro): the same symbol to id map, and NO end symbol.
    pub(crate) fn from_config_json(text: &str) -> Result<Vocab, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("config.json is not valid JSON: {e}"))?;
        let obj = v.get("vocab").filter(|x| x.is_object()).ok_or("config.json has no \"vocab\" object")?;
        let mut vocab = Vocab::from_json(&obj.to_string())?;
        vocab.end = None;
        Ok(vocab)
    }

    /// Reads `vocab.json` from a file (at most 1 MiB).
    pub(crate) fn load(path: &Path) -> Result<Vocab, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("cannot open vocab.json: {e}"))?;
        if meta.len() > (1 << 20) {
            return Err("vocab.json is larger than 1 MiB".into());
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read vocab.json: {e}"))?;
        Vocab::from_json(&text)
    }

    pub(crate) fn len(&self) -> usize {
        self.ids.len()
    }

    pub(crate) fn id(&self, c: char) -> Option<i64> {
        self.ids.get(&c).copied()
    }

    /// The vocabulary character a phoneme character stands for: itself, or `,` for `(` and `)` when those are not symbols.
    fn mapped(&self, c: char) -> Option<char> {
        if self.ids.contains_key(&c) {
            Some(c)
        } else if (c == '(' || c == ')') && self.ids.contains_key(&',') {
            Some(',')
        } else {
            None
        }
    }

    /// The phoneme string without the characters the vocabulary does not know, and what was dropped.
    pub(crate) fn filter(&self, phonemes: &str) -> (String, Dropped) {
        let mut kept = String::with_capacity(phonemes.len());
        let mut set = BTreeSet::new();
        let mut count = 0usize;
        for c in phonemes.chars() {
            match self.mapped(c) {
                Some(m) => kept.push(m),
                None => {
                    // planted defect: the dropped characters are not counted
                    if !super::plant(2) {
                        count += 1;
                        set.insert(c);
                    }
                }
            }
        }
        (kept, Dropped { chars: set.into_iter().collect(), count })
    }

    /// The graph input for a phoneme string: `[0] + ids + [10] + [0]`, unknown characters dropped and counted.
    pub(crate) fn encode(&self, phonemes: &str) -> Encoded {
        let (kept, dropped) = self.filter(phonemes);
        let mut ids = Vec::with_capacity(kept.chars().count() + 3);
        if !super::plant(10) {
            ids.push(PAD_ID);
        }
        for c in kept.chars() {
            if let Some(id) = self.id(c) {
                ids.push(id);
            }
        }
        if !super::plant(10) {
            if let Some(end) = self.end {
                ids.push(end);
            }
            ids.push(PAD_ID);
        }
        Encoded { ids, dropped: dropped.chars, dropped_count: dropped.count }
    }
}

/// The characters left out of a phoneme string.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Dropped {
    pub chars: Vec<char>,
    pub count: usize,
}
