//! What each embedding model expects around the text (D142). Taken from the model cards, as data:
//! - Qwen3-Embedding: the question carries `Instruct: ...\nQuery:`; passages are plain.
//! - EmbeddingGemma: `task: search result | query: {question}` and `title: {title | "none"} | text: {passage}`
//!   (card of google/embeddinggemma-300m, "Prompt Instructions"; the file name plays the title).
//! - BGE-M3: nothing ("no longer requires adding instructions to the queries", card of BAAI/bge-m3).
//!
//! The family comes from the file name, as for the instruction of Qwen3-Embedding in D104. An unknown model gets plain text.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    Qwen3Embedding,
    EmbeddingGemma,
    BgeM3,
    Other,
}

pub fn family(file: &str) -> Family {
    let n = file.to_ascii_lowercase();
    if n.contains("qwen3-embedding") {
        Family::Qwen3Embedding
    } else if n.contains("embeddinggemma") {
        Family::EmbeddingGemma
    } else if n.contains("bge-m3") {
        Family::BgeM3
    } else {
        Family::Other
    }
}

/// The text embedded for a question.
pub fn query_input(file: &str, question: &str) -> String {
    match family(file) {
        Family::Qwen3Embedding => format!("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{question}"),
        Family::EmbeddingGemma => format!("task: search result | query: {question}"),
        Family::BgeM3 | Family::Other => question.to_string(),
    }
}

/// The text embedded for a passage of the file `rel`. Qwen3-Embedding and the others keep the form of D104
/// (name, a line break, the passage), so the vectors of indexes made before stay valid.
pub fn document_input(file: &str, rel: &str, passage: &str) -> String {
    match family(file) {
        Family::EmbeddingGemma => format!("title: {} | text: {passage}", rel.replace(['\r', '\n'], " ")),
        _ => format!("{rel}\n{passage}"),
    }
}
