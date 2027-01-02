//! K2-Horizon 3.7B (`general.architecture = "k2-horizon"`, IFM / MBZUAI, Apache 2.0; the published files are named `K2-Horizon-4B-*`): what the
//! main path of `model.rs` needs to know, the norm of the architecture and its pre-tokenizer.
//!
//! Read from llama.cpp b13683 (MIT): `src/models/k2-horizon.cpp` (the whole file), `llama_model_rope_type` (NeoX pairs), `ggml-cpu/ops.cpp`
//! (`ggml_compute_forward_rms_norm_f32`: the mean of the squares over the FIRST dimension, the epsilon added to that mean),
//! `llama-vocab.cpp` (the pre-tokenizer name `k2-horizon`, `<|ifm|im_end|>` in the list of end-of-generation names) and `unicode.cpp`
//! (`unicode_split_k2_horizon`, the hand-written splitter llama.cpp runs for that name), and from the header of `K2-Horizon-4B-Q4_K_M.gguf` of
//! `IFM/K2-Horizon-3.7B-GGUF` (metadata read by range requests on 2027-01-01 by the survey of round a76; no weight was downloaded).
//! WRITTEN, NOT COMPILED AND NOT RUN by its author: only the comparison of the real file with llama.cpp decides whether this reading is right.
//!
//! The builder of llama.cpp supports a lot this file does not use (a mixture of experts, routed value experts "MoVA", a softplus output gate,
//! a norm per head on Q and K). The published 3.7B file has `expert_count = 0` and 327 tensors = 36 x 9 + 3: per layer `attn_norm`, `attn_q`,
//! `attn_k`, `attn_v`, `attn_output`, `ffn_norm`, `ffn_up`, `ffn_gate`, `ffn_down`, plus `token_embd`, `output_norm` and `output`. So it is the
//! plain pre-norm SwiGLU layer the main path already computes (32 query heads on 8 KV heads of 128, NeoX RoPE on the whole head with base 1e7,
//! no window, no Q/K norm, no bias, an output matrix of its own), with ONE difference:
//! - the **group RMS norm** (`attention.group_norm_groups` = 2): every norm of the model (attention input, feed-forward input, final) cuts
//!   the vector into `groups` contiguous slices of equal length, normalises each slice by its own root mean square, and then multiplies by the
//!   weight of the whole width (`ggml_reshape_3d(cur, n_embd / n_groups, n_groups, n_tokens)`, `ggml_rms_norm`, reshape back, `ggml_mul`).
//!
//! Everything the builder supports and this round does not compute is REFUSED by `plan` (the 1B, 7B and 32B siblings may use it).
//!
//! The pre-tokenizer `k2-horizon` is the Llama 3 expression with the letter runs widened to `\p{L} | \p{M} | U+200C | U+200D` (so a combining
//! mark or a zero-width joiner never cuts a word) and digits in groups of one to three. `next_pretoken` follows the C++ of
//! `unicode_split_k2_horizon` branch by branch, not the expression in its comment.
//!
//! The chat is rendered from the Jinja of the file (884 lines, almost all of it the presentation of tools) by the generic path
//! (`chat_generic.rs`); `<|ifm|im_end|>` closes every turn and ends an answer. The model thinks between `<ifm|think>` and `</ifm|think>`
//! (tokens of the vocabulary that are not control tokens; `<ifm|think_fast>` and `<ifm|think_faster>` for the efforts medium and low).
//!
//! The thinking and the rest of the program (0.9.14). The program knows a thinking block as the TEXT `<think>` ... `</think>`, and a prompt
//! that ends inside the block (Qwen 3.5, Maple, the DeepSeek-R1 distills) gives an answer `reasoning</think>answer` without the opening tag.
//! K2-Horizon is put in that same form, in three places:
//! - decoding (`think_ids`, used by `Tokenizer::token_bytes`, `token_named` and `render_all`): the ids of the three opening marks read as
//!   `<think>` and the ids of the three closing marks as `</think>`, so the answer is `why\n</think>\nanswer`, the mark of the model never
//!   shows as text, and `think_limit` finds the open block at the end of the prompt and closes it with the TOKEN of the model. Encoding is
//!   untouched: the template writes the marks of the model and the prompt has the same ids as before;
//! - history (`split_history`, used by `chat_generic::GenericChat::render_opts`): an earlier answer kept as `<think>why</think>answer`, or as
//!   it was streamed (`why\n</think>\nanswer`), goes to the template as `reasoning_content` = why and `content` = answer, cut by the rule the
//!   template itself applies to `</ifm|think>` inside the content; the template then writes `<ifm|think>\nwhy\n</ifm|think>\nanswer`;
//! - the switches: the template reads `enable_thinking` (the tokenizer reports a thinking switch) and `reasoning_effort` with the words high,
//!   medium and low (`template_reads_effort`; any other word makes the template raise, so no other word is passed).
//! NOT covered: a block opened with `<ifm|think_fast>` is written back to the history as `<ifm|think>` (the kept text does not say which mark
//! opened it; the template does the same with `reasoning_content`), and when `think_limit` cuts such a block it closes it with `</ifm|think>`.
//!
//! Planted bugs (`BURITI_PLANT_A76_K2=n`, tests only): 1 one group (the ordinary RMS norm), 2 the groups are taken interleaved instead of as
//! contiguous slices, 3 each group is multiplied by the first slice of the weight, 4 the final norm alone is not grouped, 5 a file with an
//! attention output gate (`attn_gate`) is accepted, 6 a mark or a zero-width joiner cuts a word (the Llama 3 split), 7 every digit alone,
//! 8 a file with experts is accepted, 9 `<|ifm|im_end|>` does not end an answer, 10 the pass that serves several conversations at once
//! (`multi.rs`) uses the ordinary norm, 11 a BOS is put before a plain text although the file does not ask for one, 12 the think marks keep
//! their own text (`<ifm|think>`, `</ifm|think>`), 13 only the first pair of marks is read as think tags (not the fast and faster ones), 14 an
//! earlier answer kept as `<think>why</think>answer` goes to the template as it is, 15 the answer of such a turn is cut after the FIRST closing
//! tag instead of the last, 16 the reasoning effort does not reach the template, 17 `token_named("</think>")` does not find the mark (the limit
//! on the thinking would close the block with plain text), 18 the tokenizer reports no thinking switch.

use crate::native::gguf::Gguf;
use crate::native::quant::dot_f32;
use crate::native::ucat::{category, LETTER, MARK, NUMBER};

pub(crate) const ARCH: &str = "k2-horizon";
/// `tokenizer.ggml.pre` of the published files.
pub(crate) const PRE: &str = "k2-horizon";
/// The token that closes every turn of the chat template; llama.cpp b13683 lists the name as an end-of-generation token.
pub(crate) const IM_END: &str = "<|ifm|im_end|>";

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A76_K2").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_: u32) -> bool {
    false
}

/// The three pairs of think marks of the template (`<tag>` opens, `</tag>` closes), in the order of the efforts of `EFFORTS`.
pub(crate) const THINK_TAGS: [&str; 3] = ["ifm|think", "ifm|think_fast", "ifm|think_faster"];
/// The words the template accepts as `reasoning_effort`; it raises on any other.
pub(crate) const EFFORTS: [&str; 3] = ["high", "medium", "low"];
/// The think tags of the rest of the program.
const PLAIN_OPEN: &str = "<think>";
const PLAIN_CLOSE: &str = "</think>";

/// The ids of the opening and of the closing think marks of a vocabulary (`find` = the id of a token by its exact text): the tokenizer reads
/// the first list as `<think>` and the second as `</think>`. `None` without the pair `<ifm|think>` / `</ifm|think>`; a fast or faster mark
/// counts only as a whole pair. Planted 12: no mark is read as a think tag. Planted 13: only the first pair.
pub(crate) fn think_ids(find: impl Fn(&str) -> Option<u32>) -> Option<(Vec<u32>, Vec<u32>)> {
    if plant(12) {
        return None;
    }
    let (mut open, mut close) = (Vec::new(), Vec::new());
    for (i, tag) in THINK_TAGS.iter().enumerate() {
        match (find(&format!("<{tag}>")), find(&format!("</{tag}>"))) {
            (Some(o), Some(c)) => {
                open.push(o);
                close.push(c);
            }
            _ if i == 0 => return None,
            _ => {}
        }
        if plant(13) {
            break;
        }
    }
    Some((open, close))
}

/// Is this the chat template of the family (turns between the `ifm` marks, the think block of the model)?
pub(crate) fn is_template(tmpl: &str) -> bool {
    tmpl.contains("<|ifm|im_start|>") && tmpl.contains("</ifm|think>")
}

/// The template reads `reasoning_effort` with the words of `EFFORTS`. Planted 16: the effort is never passed.
pub(crate) fn template_reads_effort(tmpl: &str) -> bool {
    is_template(tmpl) && tmpl.contains("reasoning_effort") && !plant(16)
}

/// An earlier answer as the program keeps it (`<think>why</think>answer`, or `why</think>answer` as it was streamed after a prompt that had
/// opened the block): (why, answer), cut by the rule the template applies to its own mark inside the content
/// (`content.split(close)[0].rstrip('\n').split(open)[-1].lstrip('\n')` and `content.split(close)[-1].lstrip('\n')`). `None` for a text
/// without the closing tag. Planted 14: never cut. Planted 15: the answer starts after the first closing tag.
pub(crate) fn split_history(content: &str) -> Option<(&str, &str)> {
    if plant(14) {
        return None;
    }
    let first = content.find(PLAIN_CLOSE)?;
    let last = if plant(15) { first } else { content.rfind(PLAIN_CLOSE)? };
    let why = content[..first].trim_end_matches('\n');
    let why = why.rsplit(PLAIN_OPEN).next().unwrap_or(why).trim_start_matches('\n');
    Some((why, content[last + PLAIN_CLOSE.len()..].trim_start_matches('\n')))
}

/// The number of groups of every norm of the model (1 = the ordinary RMS norm), after refusing every variant of the architecture this
/// engine would compute differently from llama.cpp.
pub(crate) fn plan(g: &Gguf, n_embd: usize, n_layer: usize) -> Result<usize, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let count = |k: &str| g.u64(&key(k)).unwrap_or(0);
    if count("expert_count") > 0 && !plant(8) {
        return Err(format!("{ARCH}: this file has a mixture of experts ({ARCH}.expert_count > 0), which the own engine does not compute for this architecture yet (only the dense K2-Horizon 3.7B). Use the llama.cpp engine."));
    }
    if count("attention.value_expert_count") > 0 {
        return Err(format!("{ARCH}: this file has routed value experts ({ARCH}.attention.value_expert_count > 0), which the own engine does not compute yet (only the dense K2-Horizon 3.7B). Use the llama.cpp engine."));
    }
    // tensors the builder of llama.cpp reads when they exist and that change the result: the softplus gate on the attention output, a norm
    // per head on Q and K (one weight per head: not the shared per-head weight the main path has for Qwen3), the routed value experts
    for i in 0..n_layer {
        for t in ["attn_gate.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_v_gate.weight", "attn_v_exps.weight"] {
            if g.tensors.contains_key(&format!("blk.{i}.{t}")) && !(plant(5) && t == "attn_gate.weight") {
                return Err(format!("{ARCH}: this file has the tensor blk.{i}.{t}, a part of the architecture the own engine does not compute yet (only the dense K2-Horizon 3.7B, which has none). Use the llama.cpp engine."));
            }
        }
    }
    // llama.cpp: a missing key or 0 means one group; `GGML_ASSERT(n_groups > 0 && cur->ne[0] % n_groups == 0)`
    let groups = match count("attention.group_norm_groups") {
        0 => 1,
        n => n as usize,
    };
    if groups > n_embd || n_embd % groups != 0 {
        return Err(format!("inconsistent hyperparameters in the model ({ARCH}.attention.group_norm_groups = {groups} does not divide embedding_length = {n_embd})"));
    }
    Ok(groups)
}

/// The norm of the architecture: `groups` contiguous slices of `x`, each divided by its own root mean square (the epsilon is added to the
/// mean of the squares of the slice), then the weight `w` of the whole width. With one group it IS `rmsnorm`, the same bits as before for
/// every other model. The three CPU paths (one token, a batch, several conversations) call this one function, so they agree bit for bit.
pub(super) fn norm(groups: usize, out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    if groups <= 1 || plant(1) {
        return super::rmsnorm(out, x, w, eps);
    }
    let len = x.len() / groups;
    if plant(2) {
        // planted: group g is every `groups`-th value from g on
        for g in 0..groups {
            let ss: f32 = (g..x.len()).step_by(groups).map(|i| x[i] * x[i]).sum();
            let inv = 1.0 / (ss / len as f32 + eps).sqrt();
            for i in (g..x.len()).step_by(groups) {
                out[i] = x[i] * inv * w[i];
            }
        }
        return;
    }
    for g in 0..groups {
        let (lo, hi) = (g * len, (g + 1) * len);
        let xs = &x[lo..hi];
        let inv = 1.0 / (dot_f32(xs, xs) / len as f32 + eps).sqrt();
        // planted 3: every group takes the first slice of the weight
        let ws = if plant(3) { &w[..len] } else { &w[lo..hi] };
        for ((o, xv), wv) in out[lo..hi].iter_mut().zip(xs).zip(ws) {
            *o = xv * inv * wv;
        }
    }
}

/// `norm` as the pass that serves several conversations at once calls it (`multi.rs`). Planted 10: that pass alone forgets the groups.
pub(super) fn norm_multi(groups: usize, out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    norm(if plant(10) { 1 } else { groups }, out, x, w, eps)
}

impl super::Model {
    /// The groups of the final norm (`output_norm`): the same number as in the layers (llama.cpp has one `n_norm_groups` for the model).
    /// Planted 4: the final norm alone is the ordinary one.
    pub(super) fn out_groups(&self) -> usize {
        if plant(4) {
            return 1;
        }
        self.layers.last().map_or(1, |l| l.norm_groups)
    }
}

/// End (exclusive) of the pre-token that starts at `i`: `unicode_split_k2_horizon` of llama.cpp b13683, branch by branch.
///   `(?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+ | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+`
/// The classes come from the table of llama.cpp (`ucat`), as for `qwen35`: Rust's `is_alphabetic` counts some marks as letters. White space
/// is Rust's `is_whitespace`, as in the other splitters of the engine.
pub(crate) fn next_pretoken(c: &[char], i: usize) -> usize {
    let n = c.len();
    let ch = c[i];
    let is_nl = |x: char| x == '\r' || x == '\n';
    let letter = |x: char| category(x) == LETTER;
    let number = |x: char| category(x) == NUMBER;
    // `_is_k2_letter`: a letter, a mark, the zero-width non-joiner or the zero-width joiner. Planted 6: letters only (the Llama 3 split).
    let word = |x: char| letter(x) || ((category(x) == MARK || x == '\u{200C}' || x == '\u{200D}') && !plant(6));
    // `[^\s\p{L}\p{N}]`: marks and joiners are in this class (llama.cpp tests `is_letter` here, not `_is_k2_letter`)
    let other = |x: char| !x.is_whitespace() && !letter(x) && !number(x);

    // 1) contractions, case folded (`unicode_fold_contraction`: the lowercase letter, and the long s U+017F counts as s)
    if ch == '\'' && i + 1 < n {
        let fold = |x: char| if x == '\u{17F}' { 's' } else { x.to_lowercase().next().unwrap_or(x) };
        let a = fold(c[i + 1]);
        if matches!(a, 's' | 't' | 'm' | 'd') {
            return i + 2;
        }
        if i + 2 < n && matches!((a, fold(c[i + 2])), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            return i + 3;
        }
    }
    // 2) `[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+`: this character when it is of the run, or one prefix character before the run
    if !is_nl(ch) && !number(ch) && (word(ch) || (i + 1 < n && word(c[i + 1]))) {
        let mut k = i + 1;
        while k < n && word(c[k]) {
            k += 1;
        }
        return k;
    }
    // 3) `\p{N}{1,3}`. Planted 7: one digit.
    if number(ch) {
        let group = if plant(7) { 1 } else { 3 };
        let mut k = i + 1;
        while k < n && k - i < group && number(c[k]) {
            k += 1;
        }
        return k;
    }
    // 4) ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    let j = if ch == ' ' { i + 1 } else { i };
    let mut k = j;
    while k < n && other(c[k]) {
        k += 1;
    }
    if k > j {
        while k < n && is_nl(c[k]) {
            k += 1;
        }
        return k;
    }
    // 5..7) white space
    let mut ws = i;
    while ws < n && c[ws].is_whitespace() {
        ws += 1;
    }
    if ws > i {
        // 5) `\s*[\r\n]+`: up to the last line break of the run
        if let Some(m) = (i..ws).rev().find(|&m| is_nl(c[m])) {
            return m + 1;
        }
        // 6) `\s+(?!\S)`: the last space is left to the next pre-token when something follows; 7) `\s+`
        if ws == n || ws - 1 == i {
            return ws;
        }
        return ws - 1;
    }
    i + 1
}
