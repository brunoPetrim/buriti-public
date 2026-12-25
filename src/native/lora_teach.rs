//! A55-TEACH (DS-3 of `docs/ROADMAP-DEEPSEEK.md`): what the LoRA trainer will SEE for the first example of a data file, with the STUDENT's own
//! chat template. Child module of `lora_train` (it reaches the private pieces of the trainer: the turn markers, `make_example`, the loss plan).
//!
//! The data file (the data step of `src/distill/`) holds chat messages whose assistant text may carry a think block. WHERE that block goes, and
//! whether it is shown to the model at all, is decided by the renderer of the student's family (`Tokenizer::chat_prompt`, the same function
//! the trainer calls for every example), never by the file. [`render_first`] renders the first example with that function, applies the
//! assistant-only loss mask THE TRAINER USES (`make_example`), checks the mask independently ([`verify_mask`]: the counted tokens are exactly
//! the tokens after each assistant opener up to and including its end-of-turn token) and returns the text, the token ids, the counted
//! positions and what became of the think block ([`ThinkState`]).
//!
//! Proof (tests below, no model file): hand-made token lists with ChatML-like markers; a mask moved by one token in either direction is
//! refused by `verify_mask`; planted bugs `BURITI_PLANT_A55_TEACH=20` (mask +1), `21` (mask -1), `22` (no mask, through the trainer's own planted
//! switch of `make_example`), `23` (a hidden think block reported as trained) are caught. NOT covered: no real chat template was rendered by
//! a test (an ignored test, `a55_teach_real_render`, does it on a GGUF given by `BURITI_TEST_MODEL`); the rendered text was not compared with
//! what llama.cpp renders for the same messages (the project's own `tools/compare-tokens.ps1` is the method for that).

use super::*;
use std::path::Path;

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A55_TEACH").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// What became of the reasoning of the example in the rendered training text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkState {
    /// the example has no think block
    None,
    /// the block is in the text and inside the counted (trained) tokens
    Trained,
    /// the block is in the text but outside the counted tokens (the model sees it and is not trained to write it)
    ShownNotTrained,
    /// the template of this family dropped the block: the model is trained on the answer only
    Hidden,
}

/// `in_example`: some assistant message of the example holds a closing think tag. `text` = the whole rendered example, `counted` = the text
/// of the counted tokens.
pub fn think_state(in_example: bool, text: &str, counted: &str) -> ThinkState {
    if !in_example {
        return ThinkState::None;
    }
    let shown = text.contains("</think>");
    let trained = counted.contains("</think>");
    if plant(23) {
        // planted: a block that the template dropped is reported as trained
        return ThinkState::Trained;
    }
    match (shown, trained) {
        (_, true) => ThinkState::Trained,
        (true, false) => ThinkState::ShownNotTrained,
        (false, false) => ThinkState::Hidden,
    }
}

/// The independent check of the loss mask. `counted` = the token positions that count for the loss, `ids` = the tokens of the example (after
/// the cut to the context), `mk` = the tokens that open and close an assistant turn. The counted set must be EXACTLY: for every opener, the
/// tokens after it up to and including the end-of-turn tokens (a turn that never closes counts to the end of the list). One token more or
/// less, at either end, is an error. Returns the number of assistant turns that have at least one counted token.
fn verify_mask(ids: &[u32], counted: &[usize], mk: &TurnMarkers) -> Result<usize, String> {
    if mk.start.is_empty() || mk.end.is_empty() {
        return Err("the assistant start and end markers must not be empty".to_string());
    }
    let n = ids.len();
    for w in counted.windows(2) {
        if w[0] >= w[1] {
            return Err(format!("the counted positions are not strictly ascending ({} then {})", w[0], w[1]));
        }
    }
    if let Some(&l) = counted.last() {
        if l >= n {
            return Err(format!("the counted position {l} is outside the {n} tokens"));
        }
    }
    let mut expect = vec![false; n];
    let (mut turns, mut i) = (0usize, 0usize);
    while i < n {
        if !ids[i..].starts_with(&mk.start) {
            i += 1;
            continue;
        }
        let begin = i + mk.start.len();
        let mut k = begin;
        let mut close = None;
        while k < n {
            if ids[k..].starts_with(&mk.end) {
                close = Some(k);
                break;
            }
            k += 1;
        }
        let to = match close {
            Some(k) => k + mk.end.len(),
            None => n,
        };
        for flag in expect.iter_mut().take(to).skip(begin) {
            *flag = true;
        }
        if to > begin {
            turns += 1;
        }
        i = to.max(i + 1);
    }
    let mut got = vec![false; n];
    for &j in counted {
        got[j] = true;
    }
    for j in 0..n {
        if expect[j] != got[j] {
            return Err(format!("the loss mask is wrong at token {j}: it {} count, and it {}", if got[j] { "does" } else { "does not" }, if expect[j] { "should" } else { "should not" }));
        }
    }
    Ok(turns)
}

/// The mask of one rendered example, as the trainer builds it.
#[derive(Clone, Debug, PartialEq)]
struct IdsReport {
    ids: Vec<u32>,
    counted: Vec<usize>,
    turns: usize,
    unterminated: bool,
    /// the example was longer than the context and was cut to this many tokens
    cut_to: Option<usize>,
}

/// Builds the training example from the rendered token ids with `make_example` (the function the trainer calls), reads the counted positions
/// out of its loss plan (the hidden state of position j-1 predicts token j, so the counted token is `pos + 1`) and checks them with
/// [`verify_mask`]. `ctx` 0 = no cut.
fn describe_ids(ids: &[u32], mk: &TurnMarkers, ctx: usize, vocab: usize) -> Result<IdsReport, String> {
    // planted bug 22 asks the trainer's own switch (9) for "every token counts"
    let ex = make_example(ids, mk, ctx, vocab, if plant(22) { 9 } else { 0 })?
        .ok_or_else(|| crate::errcode::coded("err_teach_no_answer", &[], "The first example has no assistant answer inside the context, so the trainer would learn nothing from it."))?;
    let mut counted: Vec<usize> = ex.plan.pos.iter().map(|p| p + 1).collect();
    if plant(20) {
        for c in counted.iter_mut() {
            *c += 1;
        }
    }
    if plant(21) {
        for c in counted.iter_mut() {
            *c = c.saturating_sub(1);
        }
    }
    let turns = verify_mask(&ex.tokens, &counted, mk)?;
    Ok(IdsReport { ids: ex.tokens.clone(), counted, turns, unterminated: ex.unterminated, cut_to: (ctx > 0 && ids.len() > ctx).then_some(ctx) })
}

/// The first example as the trainer will see it.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Rendered {
    pub arch: String,
    /// the whole example as the student's template writes it (special tokens shown as text)
    pub text: String,
    pub ids: Vec<u32>,
    /// the token positions that count for the loss
    pub counted: Vec<usize>,
    /// the text of the counted tokens (what the student is trained to write)
    pub counted_text: String,
    pub turns: usize,
    pub unterminated: bool,
    pub cut_to: Option<usize>,
    pub think: ThinkState,
}

/// Renders `e` with the chat template of the model file at `path` (a dense GGUF the trainer covers). Reads the header, the tokenizer and the
/// configuration only; no weight is read.
pub fn render_first(path: &Path, e: &crate::lora_data::Example, ctx: usize) -> Result<Rendered, String> {
    let arch = product::supports(path).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be trained here ({k}): only {} are covered.", product::COVERED_TEXT)))?;
    let g = Gguf::open(path)?;
    let (_, _, vocab) = real_cfg(&g)?;
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
    let mk = product::turn_markers(&g, &tok)?;
    let sup = tok.tool_support();
    let msgs = crate::lora_tools::render_example(&sup, e)?;
    let ids = tok.chat_prompt(&msgs);
    let rep = describe_ids(&ids, &mk, ctx, vocab)?;
    let text = tok.render_all(&rep.ids);
    let counted_ids: Vec<u32> = rep.counted.iter().map(|&j| rep.ids[j]).collect();
    let counted_text = tok.render_all(&counted_ids);
    let in_example = e.msgs.iter().any(|m| m.role == "assistant" && m.content.contains("</think>"));
    let think = think_state(in_example, &text, &counted_text);
    Ok(Rendered { arch, text, ids: rep.ids, counted: rep.counted, counted_text, turns: rep.turns, unterminated: rep.unterminated, cut_to: rep.cut_to, think })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ChatML-like markers: start = [1 (<|im_start|>), 5 (assistant), 3 (newline)], end = [4 (<|im_end|>)]
    fn mk() -> TurnMarkers {
        TurnMarkers { start: vec![1, 5, 3], end: vec![4] }
    }

    // user turn (1 2 3 | 10 11 | 4 3), assistant turn (1 5 3 | 20 21 22 | 4) and a trailing newline (3)
    const IDS: [u32; 15] = [1, 2, 3, 10, 11, 4, 3, 1, 5, 3, 20, 21, 22, 4, 3];
    const VOCAB: usize = 64;

    #[test]
    fn a55_teach_the_mask_counts_the_answer_and_its_end_token_only() {
        let r = describe_ids(&IDS, &mk(), 0, VOCAB).expect("a plain example");
        assert_eq!(r.counted, vec![10, 11, 12, 13], "the answer and the end-of-turn token; not the opener, not the newline after it");
        assert_eq!((r.turns, r.unterminated, r.cut_to), (1, false, None));
        assert_eq!(r.ids, IDS.to_vec());
        // two assistant turns
        let two: Vec<u32> = [&IDS[..], &IDS[..]].concat();
        let r = describe_ids(&two, &mk(), 0, VOCAB).unwrap();
        assert_eq!(r.counted, vec![10, 11, 12, 13, 25, 26, 27, 28]);
        assert_eq!(r.turns, 2);
    }

    #[test]
    fn a55_teach_a_mask_moved_by_one_token_is_refused() {
        let m = mk();
        let exact = vec![10usize, 11, 12, 13];
        assert_eq!(verify_mask(&IDS, &exact, &m), Ok(1));
        let later: Vec<usize> = exact.iter().map(|c| c + 1).collect();
        let earlier: Vec<usize> = exact.iter().map(|c| c - 1).collect();
        assert!(verify_mask(&IDS, &later, &m).is_err(), "one token later: the newline counts and the first answer token does not");
        assert!(verify_mask(&IDS, &earlier, &m).is_err(), "one token earlier: the opener counts");
        assert!(verify_mask(&IDS, &[10, 11, 12], &m).is_err(), "the end-of-turn token is missing");
        assert!(verify_mask(&IDS, &[10, 11, 12, 13, 14], &m).is_err(), "the newline after the end token counts");
        assert!(verify_mask(&IDS, &(1..15).collect::<Vec<usize>>(), &m).is_err(), "everything counts (no mask)");
        assert!(verify_mask(&IDS, &[13, 12, 11, 10], &m).is_err(), "not ascending");
        assert!(verify_mask(&IDS, &[10, 11, 12, 99], &m).is_err(), "outside the example");
        assert!(verify_mask(&IDS, &[], &TurnMarkers { start: vec![], end: vec![4] }).is_err(), "empty marker");
    }

    #[test]
    fn a55_teach_a_cut_example_is_flagged_and_a_prompt_only_example_is_refused() {
        // cut inside the answer: the turn has no end token
        let r = describe_ids(&IDS, &mk(), 12, VOCAB).unwrap();
        assert_eq!(r.counted, vec![10, 11]);
        assert!(r.unterminated);
        assert_eq!(r.cut_to, Some(12));
        assert_eq!(r.ids.len(), 12);
        // only the user turn: nothing to learn from
        let e = describe_ids(&IDS[..7], &mk(), 0, VOCAB).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_teach_no_answer"));
        // a token outside the vocabulary is an error, not a panic
        assert!(describe_ids(&IDS, &mk(), 0, 12).is_err());
    }

    #[test]
    fn a55_teach_the_think_block_is_reported_where_it_went() {
        assert_eq!(think_state(false, "x", "y"), ThinkState::None);
        assert_eq!(think_state(true, "<think>a</think>b", "<think>a</think>b"), ThinkState::Trained);
        assert_eq!(think_state(true, "<think>a</think>b", "b"), ThinkState::ShownNotTrained);
        assert_eq!(think_state(true, "b", "b"), ThinkState::Hidden, "the template of this family dropped the reasoning");
    }

    /// Real chat template on a real file (reads the tokenizer and the header only):
    /// `$env:BURITI_TEST_MODEL="<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf"; cargo test --bin buriti a55_teach_real_render -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn a55_teach_real_render() {
        let Ok(path) = std::env::var("BURITI_TEST_MODEL") else {
            println!("set BURITI_TEST_MODEL to a dense .gguf the trainer covers");
            return;
        };
        let ex = crate::lora_data::Example {
            msgs: vec![
                crate::lora_data::Msg { role: "user".into(), content: "What is 6 times 7?".into() },
                crate::lora_data::Msg { role: "assistant".into(), content: "<think>\n6 times 7 is 42.\n</think>\n\n42".into() },
            ],
        };
        let r = render_first(Path::new(&path), &ex, 256).expect("render");
        println!("arch {} think {:?} turns {} counted {} of {} tokens\n--- text ---\n{}\n--- counted ---\n{}", r.arch, r.think, r.turns, r.counted.len(), r.ids.len(), r.text, r.counted_text);
        assert!(r.counted_text.contains("42"));
    }
}
