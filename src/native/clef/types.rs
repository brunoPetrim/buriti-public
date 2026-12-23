//! Shared types of the Clef decision-model support (Cloudflare Clef, Clef-Flash, Clef 2).
//!
//! Written by the lead as the CONTRACT between the three people working on this lot:
//! the head (`head.rs`), the prompt encoder and answer mapping (`encode.rs`) and the
//! route (`src/clef_api.rs`). Additive changes are allowed (add a field, add a variant);
//! if you change or remove something, say so in your final report.
//!
//! Source of the behaviour: `joint_schema_model.py` of `Cloudflare/clef-flash` (a copy is
//! in a local copy of the repository file `flash-joint_schema_model.py` saved as .txt; read it as TEXT, never run it).

/// A half-open range of token positions `[start, end)` in `Encoded::ids`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// The three question types of the System One API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QKind {
    /// Yes/no: the options are fixed to `true` and `false`; the answer is P(true).
    Noul,
    /// Pick one of 2 to 26 named options (options sorted by key).
    Choice,
    /// Ordered levels "0", "1", ...; the answer is the expected level.
    Score,
}

/// One question as the user sent it (before encoding).
#[derive(Clone, Debug, PartialEq)]
pub struct Question {
    pub id: String,
    pub kind: QKind,
    pub instruction: String,
    /// `(option_id, description)` in the order the model sees them
    /// (noul: `true`, `false`; choice: sorted by key; score: `0`, `1`, ...).
    pub options: Vec<(String, String)>,
    /// The option ids in the order the CLIENT sent them (fork B, additive). The reference answers a `choice` by scanning the
    /// criteria in the client's order (the first of equal probabilities wins) and writes the probabilities in that order; the
    /// prompt uses `options` (sorted). Equal to the ids of `options` for `noul` and `score`.
    pub client_order: Vec<String>,
}

/// One question after encoding: where its text and its options sit in the token ids.
#[derive(Clone, Debug, PartialEq)]
pub struct EncQuestion {
    pub id: String,
    pub kind: QKind,
    /// The span the head averages for the question vector (see the Python for which text).
    pub question_span: Span,
    /// One span per option (the span the head averages for the option context vector).
    pub option_spans: Vec<Span>,
    /// The token ids of each option text (the head averages the output-embedding rows of
    /// these tokens for the "lexical" prior).
    pub option_token_ids: Vec<Vec<u32>>,
}

/// A whole encoded request: the token ids to run through the backbone and the spans.
#[derive(Clone, Debug, PartialEq)]
pub struct Encoded {
    pub ids: Vec<u32>,
    pub questions: Vec<EncQuestion>,
}

/// The probabilities the head returns for one question, one per option, summing to 1. The head answers by POSITION (the
/// order of the options of the question): `option_ids` comes back EMPTY and the caller, who knows the names, fills it or
/// reads `probs` by index (fork A, doc only).
#[derive(Clone, Debug, PartialEq)]
pub struct QuestionScores {
    pub id: String,
    pub kind: QKind,
    pub option_ids: Vec<String>,
    pub probs: Vec<f32>,
}
