//! Optional second stage of the document search (D152): the first stage (meaning plus words) picks the best `TOP` passages, a
//! reranker sorts those by how well they answer the question, and the usual budget then takes passages from the front of the new
//! order. The rest of the first stage's order follows unchanged. Off unless the request asks (`rerank: true`).
//!
//! Every way it can fail ends the same: the first stage's order is used and the answer says why in `rerank` (a short code).

use std::sync::Arc;

use super::{store, Index, Shared};
use crate::{embeddings::Mode, rerank};

/// Passages the reranker reads per question.
pub const TOP: usize = 20;
/// A passage is about 300 tokens; this keeps a passage of digits or of a rare script inside the token limit of a pair.
const MAX_PASSAGE_CHARS: usize = 3_000;

/// Does the reranker have anything to do? One passage cannot be sorted, but with the cut it can still be unrelated to the question.
fn worth_reading(ranked: usize, cut: bool) -> bool {
    if super::plant_a63(1) {
        return ranked >= 2; // planted: a single passage is never judged
    }
    ranked >= 2 || (cut && ranked == 1)
}

/// The new order of every ranked passage (the first `TOP` reranked), or the code of the reason it was not done.
/// With `cut` (ROADMAP 29, `rerank_cut.rs`) the passages the reranker finds unrelated are left out, and so is the part of the
/// first stage's order the reranker did not read; the second value is how many of the READ passages were left out.
/// `model` = the reranker the person chose (a file of the models folder or a catalog id); `None` = the first installed one.
pub(super) async fn order(st: &Shared, index: &Arc<Index>, question: &str, vector: Option<&[f32]>, cut: bool, model: Option<&str>) -> Result<(Vec<usize>, usize), &'static str> {
    let how = if vector.is_some() { store::How::Both } else { store::How::Words };
    let ranked = {
        let (index, q, v) = (index.clone(), question.to_string(), vector.map(<[f32]>::to_vec));
        tokio::task::spawn_blocking(move || store::rank(&index, &q, v.as_deref(), how)).await.map_err(|_| "rerank_failed")?
    };
    if !worth_reading(ranked.len(), cut) {
        return Ok((ranked, 0)); // nothing to sort or to judge
    }
    let (name, path) = rerank::resolve_model(&st.paths.models, model).map_err(|_| "rerank_missing")?;
    let backend = rerank::classify(&path).map_err(|_| "rerank_missing")?;
    let bin = st.paths.engine_binary();
    if backend == rerank::Backend::Llama && !bin.is_file() {
        return Err("rerank_engine_missing");
    }
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let plan = super::memory_plan(st, size).await;
    if plan.mode == Mode::Shared {
        return Err("rerank_memory");
    }
    let top = ranked.len().min(TOP);
    let texts: Vec<String> = ranked[..top].iter().map(|&i| index.passages[i].text.chars().take(MAX_PASSAGE_CHARS).collect()).collect();
    let sc = rerank::Scorer { models: st.paths.models.clone(), llama_bin: bin, llama_log: st.paths.home.join("rerank-engine.log") };
    let t0 = std::time::Instant::now();
    let scores = match rerank::score(&sc, backend, &path, question, &texts, None, plan.mode == Mode::Dedicated, plan.limits()).await {
        Ok((s, tokens)) => {
            eprintln!("[search] reranked {top} passage(s) with {name}: {tokens} tokens in {:.1}s", t0.elapsed().as_secs_f32());
            s
        }
        Err(e) => {
            eprintln!("[search] rerank with {name} failed: {}", crate::errcode::english(&e));
            return Err("rerank_failed");
        }
    };
    if cut && scores.len() == top {
        let c = super::rerank_cut::decide_probs(&scores);
        // sort only the kept passages (a NaN never comes first: filtered out before sorting)
        let mut idx: Vec<usize> = (0..top).filter(|&i| c.keep[i]).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        return Ok((idx.into_iter().map(|pos| ranked[pos]).collect(), c.dropped));
    }
    let mut out: Vec<usize> = rerank::rank(&scores, top).into_iter().map(|(pos, _)| ranked[pos]).collect();
    out.extend_from_slice(&ranked[top..]);
    Ok((out, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a63_a_single_passage_is_judged_only_when_the_cut_is_on() {
        assert!(!worth_reading(0, false) && !worth_reading(0, true), "nothing was found: the reranker is not loaded");
        assert!(!worth_reading(1, false), "one passage has nothing to be sorted against");
        assert!(worth_reading(1, true), "one passage can still be unrelated to the question");
        assert!(worth_reading(2, false) && worth_reading(2, true));
    }
}
