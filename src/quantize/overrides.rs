//! "How to quantize": per-tensor format overrides (the counterpart of `llama-quantize --tensor-type`,
//! `--output-tensor-type` and `--token-embedding-type`).
//!
//! An override replaces the format the mix rules would give to every tensor it matches. As in llama.cpp, a tensor that is
//! overridden does NOT go through the mix rules at all, so it does not advance their layer counters (`i_attention_wv`,
//! `i_ffn_down`); the row-length fallback still applies afterwards (an override to Q6_K on a tensor whose rows are not a
//! multiple of 256 becomes Q8_0, with the fallback warning).
//!
//! Targets: `output`, `token_embd`, `attn_v` (also the fused `attn_qkv` and `attn_kv_b`, which llama.cpp treats as
//! attention-v like), `attn_k`, `attn_q`, `attn_output`, `ffn_down`, `ffn_up`, `ffn_gate`, or `name:<substring>` for any
//! tensor whose name contains the substring. A `name:` override beats a category override; among overrides of the same
//! kind the LAST one wins. On a model with tied embeddings (no `output.weight`), `token_embd` uses the `output` override
//! unless it has one of its own, like the output rule of llama.cpp.

use super::{plant, rules::Cat};
use crate::{errcode::coded, native::gguf::Dtype};

/// One override: `target` and the format name `to` (canonical, e.g. "Q8_0").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Override {
    pub target: String,
    pub to: String,
}

/// The category targets, in the order the UI lists them.
pub const TARGETS: [&str; 9] = ["output", "token_embd", "attn_v", "attn_k", "attn_q", "attn_output", "ffn_down", "ffn_up", "ffn_gate"];

/// The formats an override may name: what the quantizer can write, plus F16.
pub fn type_allowed(d: Dtype) -> bool {
    super::kernels::can_produce(d) || d == Dtype::F16
}

/// Parses a format name ("Q8_0", "q6_k", "Q4_K_M" = Q4_K, "F16") into a format an override may name.
pub(super) fn parse_type(s: &str) -> Option<Dtype> {
    let mut t = s.trim().to_ascii_uppercase().replace('-', "_");
    // the file-type spellings of the K formats ("Q4_K_M", "Q3_K_S") name the tensor format
    if t.starts_with('Q') && t.contains("_K_") {
        let stripped: Option<String> = t.strip_suffix("_S").or_else(|| t.strip_suffix("_M")).or_else(|| t.strip_suffix("_L")).map(str::to_string);
        if let Some(st) = stripped {
            t = st;
        }
    }
    let d = (0..64u32).filter_map(super::kernels::from_ggml_id).find(|d| Dtype::NAMES[*d as usize] == t)?;
    type_allowed(d).then_some(d)
}

fn canonical(d: Dtype) -> String {
    Dtype::NAMES[d as usize].to_string()
}

/// What an `Override` means after validation.
#[derive(Clone, Debug)]
pub(super) enum Matcher {
    Cats(&'static [Cat]),
    Name(String),
}

fn matcher_of(target: &str) -> Result<Matcher, String> {
    let bad = || coded("err_quant_override_target", &[target], format!("Unknown quantization override target: {target}."));
    if let Some(sub) = target.strip_prefix("name:") {
        if sub.is_empty() {
            return Err(bad());
        }
        return Ok(Matcher::Name(sub.to_string()));
    }
    Ok(Matcher::Cats(match target {
        "output" => &[Cat::Output],
        "token_embd" => &[Cat::TokenEmbd],
        "attn_v" => &[Cat::AttnV, Cat::AttnQkv, Cat::AttnKvB],
        "attn_k" => &[Cat::AttnK],
        "attn_q" => &[Cat::AttnQ],
        "attn_output" => &[Cat::AttnOutput],
        "ffn_down" => &[Cat::FfnDown],
        "ffn_up" => &[Cat::FfnUp],
        "ffn_gate" => &[Cat::FfnGate],
        _ => return Err(bad()),
    }))
}

/// Validates one override (also one built by hand, not through `parse_override`).
pub(super) fn validate(o: &Override) -> Result<(Matcher, Dtype), String> {
    let m = matcher_of(o.target.trim())?;
    let d = parse_type(&o.to).ok_or_else(|| coded("err_quant_override_type", &[&o.to], format!("Unknown or unsupported format in a quantization override: {}.", o.to)))?;
    Ok((m, d))
}

/// `"output=Q8_0"` or `"name:blk.0.ffn_down=Q6_K"`. The target is kept as written, the format becomes canonical.
pub fn parse_override(s: &str) -> Result<Override, String> {
    let (t, f) = s.split_once('=').ok_or_else(|| {
        coded("err_quant_override_format", &[s], format!("Invalid quantization override: {s}. Use target=FORMAT, for example output=Q8_0."))
    })?;
    let t = t.trim();
    let o = Override { target: if t.starts_with("name:") { t.to_string() } else { t.to_ascii_lowercase() }, to: f.trim().to_string() };
    let (_, d) = validate(&o)?;
    Ok(Override { target: o.target, to: canonical(d) })
}

/// The text of an override list as stored in the provenance and in the command line: `output=Q8_0,token_embd=Q8_0`.
pub fn render(list: &[Override]) -> String {
    list.iter().map(|o| format!("{}={}", o.target, o.to)).collect::<Vec<_>>().join(",")
}

/// Most choices the provenance text lists one by one (a plan made by measured error can have hundreds of `name:` lines).
pub const PROVENANCE_LIST_MAX: usize = 16;

/// Like `render`, for the provenance of the output file: the first `PROVENANCE_LIST_MAX` choices, then `...(+N more)`.
/// A list that fits is exactly `render`'s text.
pub fn render_short(list: &[Override]) -> String {
    if list.len() <= PROVENANCE_LIST_MAX {
        return render(list);
    }
    let n = list.len() - PROVENANCE_LIST_MAX;
    format!("{},...(+{n} more)", render(&list[..PROVENANCE_LIST_MAX]))
}

/// The ready-made sets of overrides the screen offers.
pub fn presets() -> Vec<(&'static str, &'static str, Vec<Override>)> {
    let o = |t: &str, to: &str| Override { target: t.to_string(), to: to.to_string() };
    vec![
        ("keep_output_embd_q8", "Keep the output and the embedding table at Q8_0 (a little larger, safer)", vec![o("output", "Q8_0"), o("token_embd", "Q8_0")]),
        ("more_bits_sensitive", "Give the sensitive attention-v and ffn_down tensors Q6_K (only useful below Q6)", vec![o("attn_v", "Q6_K"), o("ffn_down", "Q6_K")]),
    ]
}

/// The overrides of a run, validated, with a flag that says which ones matched a tensor.
pub(super) struct Resolved {
    items: Vec<(Matcher, Dtype, String)>,
    used: Vec<bool>,
}

impl Resolved {
    pub(super) fn new(list: &[Override]) -> Result<Resolved, String> {
        let mut items = Vec::new();
        for o in list {
            let (m, d) = validate(o)?;
            items.push((m, d, o.target.trim().to_string()));
        }
        let used = vec![false; items.len()];
        Ok(Resolved { items, used })
    }

    /// The format for a tensor, if an override matches it.
    pub(super) fn find(&mut self, name: &str, cat: Cat, tied: bool) -> Option<Dtype> {
        // by name first: the last matching one
        let mut hit: Option<usize> = None;
        for (i, (m, _, _)) in self.items.iter().enumerate() {
            if let Matcher::Name(sub) = m {
                if name.contains(sub.as_str()) {
                    hit = Some(i);
                }
            }
        }
        if hit.is_none() {
            let wants = |m: &Matcher, c: Cat| matches!(m, Matcher::Cats(cs) if cs.contains(&c));
            for (i, (m, _, _)) in self.items.iter().enumerate() {
                if wants(m, cat) {
                    hit = Some(i);
                }
            }
            // tied embeddings: the table is also the output matrix; it takes the output override when it has none of its own
            if hit.is_none() && tied && cat == Cat::TokenEmbd && !plant(14) {
                for (i, (m, _, _)) in self.items.iter().enumerate() {
                    if wants(m, Cat::Output) {
                        hit = Some(i);
                    }
                }
            }
        }
        let i = hit?;
        self.used[i] = true;
        Some(self.items[i].1)
    }

    /// The targets that matched no tensor (a warning for the screen).
    pub(super) fn unused(&self) -> Vec<String> {
        self.items.iter().zip(&self.used).filter(|(_, u)| !**u).map(|((_, _, t), _)| t.clone()).collect()
    }
}
