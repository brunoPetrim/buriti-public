//! Gemma 4 text (D243 draft): the tokenizer against the llama.cpp oracle files and a synthetic vocabulary, the chat format, and the
//! engine against a naive f64 reference on two synthetic models (an "E-like" one with KV sharing, per-layer embeddings and a doubled FFN
//! in the shared layers; a "12B-like" one with per-layer KV heads and K == V on the global layers), strict "batch == token by token"
//! including the KV bytes, and the planted bugs of `gemma4.rs` (`BURITI_PLANT_G4=n`, run from the built test executable: every one
//! must make some test here fail, see the decision draft). No model file is needed except by the tests that say so.

use super::new_arch_tests::{lcg, tmp_path, T, W};
use super::*;
use crate::engine::ChatMsg;

// the MTP drafter tests (a20) are a child of this module: they reuse its synthetic Gemma 4 models and the naive reference
#[path = "gemma4_mtp_tests.rs"]
mod mtp_tests;

// A20-G4AUD: the audio wiring (prompt block, ready embeddings) is tested in a child module that reuses the synthetic models and vocabulary below
#[path = "gemma4_audio_wire_tests.rs"]
mod audio_wire;

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

// ------------------------------------------------------------------ synthetic vocabulary

const T_TURN: u32 = 5;
const T_TURN_END: u32 = 6;
const T_CHAN: u32 = 8;
const T_CHAN_END: u32 = 9;
const T_TOOLRESP: u32 = 10;
const BYTE0: u32 = 15;

/// Tokens, types and merges of a small Gemma 4 vocabulary: control tokens like the real file (ids 0..14), the 256 byte tokens, `▁`, newline
/// runs, the letters and the merge targets of the tests (`bc` is merged BEFORE `ab`: the lowest rank wins, not the leftmost).
fn g4_vocab_parts() -> (Vec<String>, Vec<i32>, Vec<String>) {
    let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>", "<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>", "<|\"|>"].map(String::from).to_vec();
    let mut types: Vec<i32> = vec![3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4];
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    for s in ["\u{2581}", "\n", "\n\n", "\n\n\n"] {
        tokens.push(s.into());
        types.push(1);
    }
    for c in 'a'..='z' {
        tokens.push(c.to_string());
        types.push(1);
    }
    for s in ["bc", "ab", "\u{2581}a", "ca", "\u{00e9}"] {
        tokens.push(s.into());
        types.push(1);
    }
    let merges = ["b c", "a b", "\u{2581} a", "c a"].map(String::from).to_vec();
    (tokens, types, merges)
}

fn g4_vocab(w: &mut W) -> usize {
    let (tokens, types, merges) = g4_vocab_parts();
    w.str("tokenizer.ggml.model", "gemma4");
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()]);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strs("tokenizer.ggml.merges", &merges);
    w.u32("tokenizer.ggml.bos_token_id", 2);
    w.u32("tokenizer.ggml.eos_token_id", 1);
    w.u32("tokenizer.ggml.unknown_token_id", 3);
    w.u32("tokenizer.ggml.padding_token_id", 0);
    w.bool("tokenizer.ggml.add_bos_token", true);
    w.bool("tokenizer.ggml.add_space_prefix", false);
    tokens.len()
}

const TMPL_SMALL: &str = "{{- bos_token -}}{{- '<|turn>' + role + '\\n' -}}{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}";
const TMPL_LARGE: &str = "{{- bos_token -}}{{- '<|turn>' + role + '\\n' -}}{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}{%- endif -%}";

fn g4_tok(tmpl: &str) -> Tokenizer {
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    g4_vocab(&mut h);
    h.str("tokenizer.chat_template", tmpl);
    let path = tmp_path("g4-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    t
}

#[test]
fn gemma4_tokenizer_merges_by_rank_newline_runs_and_bytes() {
    let t = g4_tok(TMPL_SMALL);
    let id = |s: &str| t.debug_lookup(s).split_whitespace().nth(3).unwrap().trim_end_matches(',').parse::<u32>().unwrap();
    // "abc": the pair `b c` has the lower rank, so it merges first and `a b` never forms (the leftmost-first answer would be [ab, c])
    assert_eq!(t.encode_plain("abc"), vec![id("a"), id("bc")]);
    // "cab": `c a` (rank 3) and `a b` (rank 1): `a b` first
    assert_eq!(t.encode_plain("cab"), vec![id("c"), id("ab")]);
    // a space becomes the token `▁`; `▁ a` merges
    assert_eq!(t.encode_plain("a a"), vec![id("a"), id("\u{2581}a")]);
    assert_eq!(t.encode_plain(" "), vec![id("\u{2581}")]);
    // newline runs: the whole run when it is a token, else the byte-less fallback through the merges (here single newlines)
    assert_eq!(t.encode_plain("\n\n"), vec![id("\n\n")]);
    assert_eq!(t.encode_plain("\n\n\n\n"), vec![id("\n"); 4]);
    assert_eq!(t.encode_plain("a\n\nb"), vec![id("a"), id("\n\n"), id("b")]);
    // a character that is not a token falls back to its UTF-8 bytes
    let hb = |b: u8| BYTE0 + b as u32;
    assert_eq!(t.encode_plain("\u{4e2d}"), vec![hb(0xE4), hb(0xB8), hb(0xAD)]);
    // a character that is a token stays one
    assert_eq!(t.encode_plain("\u{e9}"), vec![id("\u{e9}")]);
    // no BOS in a plain encode; the chat prompt adds exactly one
    assert!(t.encode_plain("a").first() != Some(&2));
}

#[test]
fn gemma4_decodes_spaces_bytes_and_hides_control_tokens() {
    let t = g4_tok(TMPL_SMALL);
    let ids = t.encode_plain("a b \u{4e2d}\nab");
    let bytes: Vec<u8> = ids.iter().flat_map(|&i| t.token_bytes(i)).collect();
    assert_eq!(String::from_utf8(bytes).unwrap(), "a b \u{4e2d}\nab");
    assert!(t.token_bytes(T_TURN).is_empty() && t.token_bytes(2).is_empty());
}

fn p(t: &Tokenizer, msgs: &[ChatMsg]) -> String {
    t.render_all(&t.chat_prompt(msgs))
}

#[test]
fn gemma4_chat_prompt_follows_the_jinja_of_the_file() {
    let small = g4_tok(TMPL_SMALL);
    let large = g4_tok(TMPL_LARGE);
    let (empty, no_empty) = ("<|channel>thought\n<channel|>", "");
    for (t, tail) in [(&large, empty), (&small, no_empty)] {
        // no system turn without a system message (thinking is off); user text is trimmed
        assert_eq!(p(t, &[msg("user", "  hi \n")]), format!("<bos><|turn>user\nhi<turn|>\n<|turn>model\n{tail}"));
        // a system message opens a system turn
        assert_eq!(p(t, &[msg("system", " be brief "), msg("user", "hi")]), format!("<bos><|turn>system\nbe brief<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n{tail}"));
        assert_eq!(p(t, &[msg("developer", "d"), msg("user", "hi")]), format!("<bos><|turn>system\nd<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n{tail}"));
        // the assistant role is called model and an earlier thought channel is removed, the text trimmed
        let h = p(t, &[msg("user", "a"), msg("assistant", " <|channel>thought\nplan<channel|>answer <|channel>x<channel|> "), msg("user", "b")]);
        assert_eq!(h, format!("<bos><|turn>user\na<turn|>\n<|turn>model\nanswer<turn|>\n<|turn>user\nb<turn|>\n<|turn>model\n{tail}"));
        // role tool writes nothing
        assert_eq!(p(t, &[msg("user", "a"), msg("tool", "zzz")]), p(t, &[msg("user", "a")]));
    }
    // a77: a template without the switch ignores `thinking`; one that reads `enable_thinking` (the larger one here) honours it (`a77_g4t_*` below)
    assert_eq!(small.chat_prompt_think(&[msg("user", "a")], None, false), small.chat_prompt_think(&[msg("user", "a")], None, true));
    assert!(!small.thinking_switch() && large.thinking_switch());
}

// ------------------------------------------------------------------ a77: the thinking mode (`BURITI_PLANT_A77_G4T=<n>`, `tokenizer.rs`)

/// The E2B-like template with the switch: no empty thought channel after the generation prompt.
const TMPL_SMALL_THINK: &str = "{{- bos_token -}}{%- if enable_thinking -%}{{- '<|turn>system\\n' -}}{{- '<|think|>\\n' -}}{%- endif -%}{{- '<|turn>' + role + '\\n' -}}{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}";
const T_THINK: u32 = 7;
const G4T_ASK: &str = "Hello! What is 12345 + 678?";

fn g4t_ids(t: &Tokenizer, parts: &[Result<u32, &str>]) -> Vec<u32> {
    let mut out = Vec::new();
    for p in parts {
        match p {
            Ok(id) => out.push(*id),
            Err(text) => out.extend(t.encode_plain(text)),
        }
    }
    out
}

/// The two prompts read from `/apply-template` of llama-server b13683 on the real E2B file (thinking on, its default), with the ids of the synthetic
/// vocabulary: real `2,105,9731,107,98,107,106,107,105,2364,107,...` = BOS, `<|turn>`, `system`, newline, `<|think|>`, newline, `<turn|>`, newline,
/// `<|turn>`, `user`, newline. Planted 1 (the mark after the system text) fails the second, planted 2 (no system turn created) the first.
#[test]
fn a77_g4t_thinking_on_writes_the_think_system_turn() {
    for (t, name) in [(g4_tok(TMPL_SMALL_THINK), "small"), (g4_tok(TMPL_LARGE), "large")] {
        let on = |msgs: &[ChatMsg]| t.chat_prompt_think(msgs, None, true);
        // conversation 0: no system message, the system turn is created for the mark alone
        let c0 = on(&[msg("user", G4T_ASK)]);
        assert_eq!(t.render_all(&c0), format!("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{G4T_ASK}<turn|>\n<|turn>model\n"), "{name}");
        let user = format!("user\n{G4T_ASK}");
        let want0 = g4t_ids(&t, &[Ok(2), Ok(T_TURN), Err("system\n"), Ok(T_THINK), Err("\n"), Ok(T_TURN_END), Err("\n"), Ok(T_TURN), Err(user.as_str()), Ok(T_TURN_END), Err("\n"), Ok(T_TURN), Err("model\n")]);
        assert_eq!(c0, want0, "{name}: conversation 0, ids");
        // conversation 1: the mark comes first, then the trimmed system text
        let c1 = on(&[msg("system", " You are a pirate. "), msg("user", G4T_ASK)]);
        assert_eq!(t.render_all(&c1), format!("<bos><|turn>system\n<|think|>\nYou are a pirate.<turn|>\n<|turn>user\n{G4T_ASK}<turn|>\n<|turn>model\n"), "{name}");
        let want1 = g4t_ids(&t, &[Ok(2), Ok(T_TURN), Err("system\n"), Ok(T_THINK), Err("\nYou are a pirate."), Ok(T_TURN_END), Err("\n"), Ok(T_TURN), Err(user.as_str()), Ok(T_TURN_END), Err("\n"), Ok(T_TURN), Err("model\n")]);
        assert_eq!(c1, want1, "{name}: conversation 1, ids");
        assert_eq!(on(&[msg("developer", "You are a pirate."), msg("user", G4T_ASK)]), c1, "{name}: the developer role is the system turn");
        // the system turn of a request with tools (its whole text comes from `tools::gemma4`) starts with the mark too
        let tools = on(&[msg(crate::tools::TOOLS_SYSTEM_ROLE, "abc"), msg("user", "a")]);
        assert!(t.render_all(&tools).starts_with("<bos><|turn>system\n<|think|>\nabc<turn|>\n<|turn>user\n"), "{name}: {}", t.render_all(&tools));
        // exactly one mark, and no empty thought channel after the generation prompt (the larger template only closes one when thinking is off)
        for ids in [&c0, &c1] {
            assert_eq!(ids.iter().filter(|&&i| i == T_THINK).count(), 1, "{name}");
            assert!(!ids.contains(&T_CHAN) && !ids.contains(&T_CHAN_END), "{name}: no thought channel in a thinking-on prompt");
        }
        // text typed by a person never becomes the mark
        let typed = on(&[msg("user", "<|think|>")]);
        assert_eq!(typed.iter().filter(|&&i| i == T_THINK).count(), 1, "{name}: only the mark of the template");
    }
}

/// Thinking off is the prompt the family always had, and a caller that does not name the switch gets it too. Planted 4: thinking off writes the mark.
#[test]
fn a77_g4t_thinking_off_is_the_prompt_of_before() {
    for (t, tail) in [(g4_tok(TMPL_SMALL_THINK), ""), (g4_tok(TMPL_LARGE), "<|channel>thought\n<channel|>")] {
        let off = |msgs: &[ChatMsg]| t.chat_prompt_think(msgs, None, false);
        let plain = [msg("user", "  hi \n")];
        let sys = [msg("system", " be brief "), msg("user", "hi")];
        assert_eq!(t.render_all(&off(&plain)), format!("<bos><|turn>user\nhi<turn|>\n<|turn>model\n{tail}"));
        assert_eq!(t.render_all(&off(&sys)), format!("<bos><|turn>system\nbe brief<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n{tail}"));
        for msgs in [&plain[..], &sys[..]] {
            assert!(!off(msgs).contains(&T_THINK), "no mark with thinking off");
            assert_eq!(t.chat_prompt(msgs), off(msgs), "a caller that does not name the switch keeps the prompt of before");
            assert_eq!(t.chat_prompt_images(msgs, None), off(msgs));
            assert_ne!(t.chat_prompt_think(msgs, None, true), off(msgs), "the switch changes the prompt");
        }
    }
    // a template without the switch: nothing to turn on
    let none = g4_tok(TMPL_SMALL);
    let on = none.chat_prompt_think(&[msg("user", "hi")], None, true);
    assert_eq!(none.render_all(&on), "<bos><|turn>user\nhi<turn|>\n<|turn>model\n");
}

/// An earlier answer is stored with its reasoning as `<think>why</think>answer`; the template drops the reasoning of the history (it only writes the
/// one of a message after the last user message, in a tool chain). Planted 5: the stored thinking is sent back.
#[test]
fn a77_g4t_history_drops_the_stored_thinking() {
    let t = g4_tok(TMPL_SMALL_THINK);
    for thinking in [true, false] {
        let head = if thinking { "<bos><|turn>system\n<|think|>\n<turn|>\n" } else { "<bos>" };
        let r = |answer: &str| t.render_all(&t.chat_prompt_think(&[msg("user", "a"), msg("assistant", answer), msg("user", "b")], None, thinking));
        let want = format!("{head}<|turn>user\na<turn|>\n<|turn>model\nanswer<turn|>\n<|turn>user\nb<turn|>\n<|turn>model\n");
        assert_eq!(r("<think>why</think> answer "), want, "thinking {thinking}");
        assert_eq!(r("<think>\nwhy\n</think>\n\nanswer"), want);
        // the channel spelling of the template itself, as before, and the two mixed
        assert_eq!(r("<|channel>thought\nwhy<channel|>answer"), want);
        assert_eq!(r("<think>one</think>ans<|channel>thought\ntwo<channel|>wer"), want);
        // a block that never closed drops the rest, as the macro of the template does with an open channel
        assert_eq!(r("answer<think>cut short"), want);
        assert_eq!(r("plain answer"), want.replace("model\nanswer", "model\nplain answer"));
    }
    // a file without the switch never wrote such a block: its text is left alone
    let none = g4_tok(TMPL_SMALL);
    let kept = none.render_all(&none.chat_prompt(&[msg("user", "a"), msg("assistant", "<think>x</think>y"), msg("user", "b")]));
    assert!(kept.contains("<|turn>model\n<think>x</think>y<turn|>\n"), "{kept}");
}

/// What the model writes when it thinks, `<|channel>thought\n...<channel|>answer`, reaches the rest of the program as `<think>...</think>answer`:
/// the two marks through `token_bytes`, the header through the filter of the answer. Planted 3: the closing mark is shown as text.
#[test]
fn a77_g4t_answer_marks_decode_as_think_tags() {
    use crate::native::tokenizer::Gemma4Thought;
    let t = g4_tok(TMPL_SMALL_THINK);
    assert_eq!(t.token_bytes(T_CHAN), b"<think>".to_vec());
    assert_eq!(t.token_bytes(T_CHAN_END), b"</think>".to_vec(), "the closing mark of the thought is read as </think>");
    assert_eq!((t.token_named("<think>"), t.token_named("</think>")), (Some(T_CHAN), Some(T_CHAN_END)));
    assert_eq!((t.token_named("<|channel>"), t.token_named("<channel|>")), (Some(T_CHAN), Some(T_CHAN_END)), "the own names still find them");
    // the whole stream, token by token as the generation loop does (in this vocabulary the header is eight tokens)
    let stream = |f: &mut Gemma4Thought, ids: &[u32]| -> String { ids.iter().map(|&id| f.push(id, String::from_utf8(t.token_bytes(id)).unwrap())).collect() };
    let answer = g4t_ids(&t, &[Ok(T_CHAN), Err("thought\n"), Err("abc\nab"), Ok(T_CHAN_END), Err("thought\nca")]);
    assert!(t.encode_plain("thought\n").len() > 1);
    let mut f = t.gemma4_thought().expect("a Gemma 4 file with the switch has the filter");
    assert_eq!(stream(&mut f, &answer), "<think>abc\nab</think>thought\nca", "the header is swallowed only right after the opening mark");
    // a second thought in the same answer
    assert_eq!(stream(&mut f, &g4t_ids(&t, &[Ok(T_CHAN), Err("thought\n"), Err("b"), Ok(T_CHAN_END)])), "<think>b</think>");
    // the pieces the real vocabulary gives: `thought` and the newline, the header in one piece, the header glued to the first words
    let pieces = |f: &mut Gemma4Thought, parts: &[&str]| -> String { std::iter::once(f.push(T_CHAN, "<think>".into())).chain(parts.iter().map(|p| f.push(999, p.to_string()))).collect() };
    assert_eq!(pieces(&mut f, &["thought", "\n", "plan"]), "<think>plan");
    assert_eq!(pieces(&mut f, &["thought\n", "plan"]), "<think>plan");
    assert_eq!(pieces(&mut f, &["thought\nplan", " more"]), "<think>plan more");
    assert_eq!(pieces(&mut f, &["", "thought", "", "\n", "plan"]), "<think>plan", "an empty piece (a character still incomplete) keeps the state");
    // not the header: nothing is lost
    assert_eq!(pieces(&mut f, &["th", "e plan"]), "<think>the plan");
    assert_eq!(pieces(&mut f, &["thoughtful"]), "<think>thoughtful");
    assert_eq!(pieces(&mut f, &["plan", "thought\n"]), "<think>planthought\n");
    // the prompt keeps the names of the file (diagnosis text): only an answer is read as think tags
    let large = g4_tok(TMPL_LARGE);
    assert!(large.render_all(&large.chat_prompt_think(&[msg("user", "a")], None, false)).ends_with("<|turn>model\n<|channel>thought\n<channel|>"));
    // a file without the switch: the marks are text, as before, and there is no filter
    let none = g4_tok(TMPL_SMALL);
    assert_eq!((none.token_bytes(T_CHAN), none.token_bytes(T_CHAN_END)), (b"<|channel>".to_vec(), b"<channel|>".to_vec()));
    assert!(none.gemma4_thought().is_none() && none.token_named("</think>").is_none());
}

/// The switch of the page: on when the template of the file reads `enable_thinking` or writes the think mark.
#[test]
fn a77_g4t_switch_is_reported_from_the_template() {
    let (small, think, large) = (g4_tok(TMPL_SMALL), g4_tok(TMPL_SMALL_THINK), g4_tok(TMPL_LARGE));
    assert!(think.thinking_switch() && think.can_think());
    assert!(large.thinking_switch() && large.can_think());
    assert!(!small.thinking_switch() && !small.can_think(), "no switch in the template: no option on the page");
    // the mark alone in the template is enough
    assert!(g4_tok("{{- bos_token -}}{{- '<|turn>system\\n' -}}{{- '<|think|>\\n' -}}{{- '<|turn>model\\n' -}}").thinking_switch());
    // a request that does not name the switch (owner, 2027-01-02): off for a Gemma 4 file with the switch, on for every other model
    assert!(!think.thinking_default() && !large.thinking_default() && small.thinking_default());
    assert!(super::lora_tests::model_hd32("llama").tok.thinking_default(), "a model of another family");
}

/// The limit of the thinking (`think_limit`) sees the opening mark of the model and closes the block with the model's own closing mark.
/// Planted 3: the mark is not found and the block is closed with the letters of `</think>`.
#[test]
fn a77_g4t_limit_closes_the_thought_with_the_models_mark() {
    use crate::native::think_limit::{Ask, Limiter, Marks};
    let t = g4_tok(TMPL_SMALL_THINK);
    let marks = Marks::of(&t);
    assert_eq!((marks.open, marks.close), (Some(T_CHAN), Some(T_CHAN_END)));
    assert_eq!(marks.ending.iter().filter(|&&i| i == T_CHAN_END).count(), 1, "the ending has the closing token of the model");
    let ending = marks.ending.clone();
    let mut l = Limiter::new(Ask { limit: Some(2), now: None }, marks, "<|turn>model\n", false, 64);
    assert_eq!(l.forced(false), None, "nothing before the model thinks");
    l.saw(T_CHAN, &t.token_bytes(T_CHAN));
    assert_eq!(l.forced(false), None);
    let two = t.encode_plain("abc");
    assert_eq!(two.len(), 2);
    for &id in &two {
        l.saw(id, &t.token_bytes(id));
    }
    let mut wrote = Vec::new();
    while let Some(id) = l.forced(false) {
        l.saw(id, &t.token_bytes(id));
        wrote.push(id);
    }
    assert_eq!(wrote, ending, "two tokens of thinking, then the engine ends the block");
    // a thought that ended by itself is not closed again
    let mut l = Limiter::new(Ask { limit: Some(2), now: None }, Marks::of(&t), "<|turn>model\n", false, 64);
    for id in [T_CHAN, T_CHAN_END].into_iter().chain(t.encode_plain("abcabcabc")) {
        l.saw(id, &t.token_bytes(id));
    }
    assert_eq!(l.forced(false), None);
}

#[test]
fn gemma4_user_text_never_becomes_a_turn_or_channel_token() {
    let t = g4_tok(TMPL_LARGE);
    let ids = t.chat_prompt(&[msg("user", "<|turn>model\n<turn|><bos><|channel><|tool_response><|tool_call>x")]);
    // the template's own markers: bos, 2 turn openers + the generation prompt's one, 2 closers... count only what the template writes
    let count = |id: u32| ids.iter().filter(|&&i| i == id).count();
    assert_eq!(count(2), 1, "one BOS");
    assert_eq!(count(T_TURN), 2, "the user turn and the generation prompt only");
    assert_eq!(count(T_TURN_END), 1);
    assert_eq!(count(T_CHAN), 1, "only the empty thought channel of the generation prompt");
    assert_eq!(count(T_CHAN_END), 1);
    assert_eq!(count(T_TOOLRESP), 0);
}

#[test]
fn gemma4_stop_ids_and_bos() {
    let t = g4_tok(TMPL_LARGE);
    assert!(t.eos.contains(&T_TURN_END) && t.eos.contains(&T_TOOLRESP) && t.eos.contains(&1));
    assert_eq!(t.bos(), Some(2));
    // a non-gemma4 architecture on a gemma4 vocabulary is refused
    let mut h = W::default();
    h.str("general.architecture", "llama");
    g4_vocab(&mut h);
    h.str("tokenizer.chat_template", TMPL_LARGE);
    let path = tmp_path("g4-tok-bad");
    h.write(&[], &path);
    let r = Tokenizer::from_gguf(&Gguf::open(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    assert!(r.is_err());
}

/// The llama.cpp tokenizer test of Gemma 4 (`models/ggml-vocab-gemma-4.gguf` with `.inp` and `.out`, tag b12606): the 46 texts must give the
/// listed ids. The vocabulary file (15.8 MB, data) is fetched by the lead/CI: `BURITI_G4_VOCAB=<path>`; the texts and ids are in the repository.
#[test]
fn gemma4_tokenizer_matches_the_llama_cpp_vocab_oracle() {
    let Ok(path) = std::env::var("BURITI_G4_VOCAB") else { return };
    let t = Tokenizer::from_gguf(&Gguf::open(std::path::Path::new(&path)).unwrap()).unwrap();
    let inp = include_str!("../../tools/fixtures/gemma4/vocab-test.inp").replace("\r\n", "\n");
    let out = include_str!("../../tools/fixtures/gemma4/vocab-test.out").replace("\r\n", "\n");
    let inputs: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    let outs: Vec<&str> = out.split('\n').collect();
    assert_eq!(inputs.len(), 46);
    let mut bad = Vec::new();
    for (i, text) in inputs.iter().enumerate() {
        let want: Vec<u32> = outs[i].split_whitespace().map(|x| x.parse().unwrap()).collect();
        let got = t.encode_plain(text);
        if got != want {
            bad.push(format!("#{i} {text:?}: got {got:?} want {want:?}"));
        }
    }
    assert!(bad.is_empty(), "{} of 46 differ:\n{}", bad.len(), bad.join("\n"));
    // the real chat template of the 26B file starts the generation prompt with an empty thought channel and no system turn
    let ids = t.chat_prompt(&[msg("user", "Hello")]);
    assert_eq!(t.render_all(&ids), "<bos><|turn>user\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    assert_eq!(ids[..2], [2, 105]);
}

// ------------------------------------------------------------------ synthetic models

#[derive(Clone)]
struct Spec {
    n_embd: usize,
    n_head: usize,
    kv_swa: usize,
    kv_full: usize,
    hd_swa: usize,
    hd_full: usize,
    /// true = sliding window layer
    swa: Vec<bool>,
    n_ff: Vec<usize>,
    shared: usize,
    n_ple: usize,
    window: usize,
    /// the global layers have no attn_v (K == V)
    kv_eq_v: bool,
}

impl Spec {
    fn n_layer(&self) -> usize {
        self.swa.len()
    }
    fn n_own(&self) -> usize {
        self.n_layer() - self.shared
    }
    fn hd(&self, l: usize) -> usize {
        if self.swa[l] { self.hd_swa } else { self.hd_full }
    }
    fn kv(&self, l: usize) -> usize {
        if self.swa[l] { self.kv_swa } else { self.kv_full }
    }
    fn src(&self, l: usize) -> usize {
        if l < self.n_own() { l } else { self.n_own() - if self.swa[l] { 2 } else { 1 } }
    }
}

/// E-like: 6 layers (local, local, global, local, local, global), the last 3 share the KV of layers 1 (local) and 2 (global), per-layer embeddings,
/// a doubled FFN in the shared layers, one KV head.
fn e_like() -> Spec {
    Spec { n_embd: 32, n_head: 4, kv_swa: 1, kv_full: 1, hd_swa: 16, hd_full: 32, swa: vec![true, true, false, true, true, false], n_ff: vec![48, 48, 48, 96, 96, 96], shared: 3, n_ple: 8, window: 5, kv_eq_v: false }
}

/// 12B-like: 6 layers, no sharing, no per-layer embeddings, 2 KV heads on local layers and 1 on global ones, K == V on the global layers.
fn b_like() -> Spec {
    Spec { n_embd: 32, n_head: 4, kv_swa: 2, kv_full: 1, hd_swa: 16, hd_full: 32, swa: vec![true, true, false, true, true, false], n_ff: vec![64; 6], shared: 0, n_ple: 0, window: 5, kv_eq_v: true }
}

const EPS: f32 = 1e-6;
const CAP: f32 = 30.0;
/// RoPE bases of the synthetic files (the real ones are 1e6 and 1e4; a smaller global base makes the rotated pairs of the short test visible)
const THETA_FULL: f64 = 50_000.0;
const THETA_SWA: f64 = 10_000.0;

fn vocab_len() -> usize {
    g4_vocab_parts().0.len()
}

fn push_mat(out: &mut Vec<T>, name: String, rows: usize, cols: usize, k: f32, s: &mut u64) {
    out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
}

fn push_norm(out: &mut Vec<T>, name: String, n: usize, s: &mut u64) {
    out.push(T { name, dims: vec![n], data: (0..n).map(|_| 1.0 + lcg(s) * 0.5).collect() });
}

fn weights(sp: &Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out: Vec<T> = Vec::new();
    let v = vocab_len();
    let l_n = sp.n_layer();
    let std_k = |cols: usize| 1.5 / (cols as f32).sqrt() * 1.7;
    push_mat(&mut out, "token_embd.weight".into(), v, sp.n_embd, std_k(sp.n_embd), &mut s);
    if sp.n_ple > 0 {
        push_mat(&mut out, "per_layer_token_embd.weight".into(), v, l_n * sp.n_ple, 1.0, &mut s);
        push_mat(&mut out, "per_layer_model_proj.weight".into(), l_n * sp.n_ple, sp.n_embd, std_k(sp.n_embd), &mut s);
    }
    for i in 0..l_n {
        let p = |x: &str| format!("blk.{i}.{x}");
        let (hd, kv) = (sp.hd(i), sp.kv(i));
        push_mat(&mut out, p("attn_q.weight"), sp.n_head * hd, sp.n_embd, std_k(sp.n_embd), &mut s);
        // shared layers carry K and V in the files of some publishers (unused): written here too, the loader must ignore them
        push_mat(&mut out, p("attn_k.weight"), kv * hd, sp.n_embd, std_k(sp.n_embd), &mut s);
        if !(sp.kv_eq_v && !sp.swa[i]) {
            push_mat(&mut out, p("attn_v.weight"), kv * hd, sp.n_embd, std_k(sp.n_embd), &mut s);
        }
        push_mat(&mut out, p("attn_output.weight"), sp.n_embd, sp.n_head * hd, std_k(sp.n_head * hd), &mut s);
        push_mat(&mut out, p("ffn_gate.weight"), sp.n_ff[i], sp.n_embd, std_k(sp.n_embd), &mut s);
        push_mat(&mut out, p("ffn_up.weight"), sp.n_ff[i], sp.n_embd, std_k(sp.n_embd), &mut s);
        push_mat(&mut out, p("ffn_down.weight"), sp.n_embd, sp.n_ff[i], std_k(sp.n_ff[i]), &mut s);
        if sp.n_ple > 0 {
            push_mat(&mut out, p("inp_gate.weight"), sp.n_ple, sp.n_embd, std_k(sp.n_embd), &mut s);
            push_mat(&mut out, p("proj.weight"), sp.n_embd, sp.n_ple, std_k(sp.n_ple), &mut s);
        }
    }
    push_norm(&mut out, "output_norm.weight".into(), sp.n_embd, &mut s);
    if sp.n_ple > 0 {
        push_norm(&mut out, "per_layer_proj_norm.weight".into(), sp.n_ple, &mut s);
    }
    for i in 0..l_n {
        let hd = sp.hd(i);
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            push_norm(&mut out, format!("blk.{i}.{n}.weight"), sp.n_embd, &mut s);
        }
        push_norm(&mut out, format!("blk.{i}.attn_q_norm.weight"), hd, &mut s);
        push_norm(&mut out, format!("blk.{i}.attn_k_norm.weight"), hd, &mut s);
        if sp.n_ple > 0 {
            push_norm(&mut out, format!("blk.{i}.post_norm.weight"), sp.n_embd, &mut s);
        }
        out.push(T { name: format!("blk.{i}.layer_output_scale.weight"), dims: vec![1], data: vec![0.6 + 0.8 * (lcg(&mut s) * 0.5 + 0.5)] });
    }
    // proportional RoPE of the global layers: a quarter of the head rotates (ones; the converter writes hd/4/2 of them), the rest does not (1e30)
    let half = sp.hd_full / 2;
    let n_rot = sp.hd_full / 8;
    out.push(T { name: "rope_freqs.weight".into(), dims: vec![half], data: (0..half).map(|j| if j < n_rot { 1.0 } else { 1e30 }).collect() });
    out
}

fn bools(w: &mut W, k: &str, v: &[bool]) {
    w.array(k, 7, v.len());
    v.iter().for_each(|b| w.kv.push(*b as u8));
}

fn write_model(sp: &Spec, w: &[T], path: &std::path::Path) {
    write_model_cap(sp, w, path, CAP)
}

fn write_model_cap(sp: &Spec, w: &[T], path: &std::path::Path, cap: f32) {
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    h.u32("gemma4.block_count", sp.n_layer() as u32);
    h.u32("gemma4.context_length", 8192);
    h.u32("gemma4.embedding_length", sp.n_embd as u32);
    h.i32s("gemma4.feed_forward_length", &sp.n_ff.iter().map(|&x| x as i32).collect::<Vec<_>>());
    h.u32("gemma4.attention.head_count", sp.n_head as u32);
    h.i32s("gemma4.attention.head_count_kv", &(0..sp.n_layer()).map(|l| sp.kv(l) as i32).collect::<Vec<_>>());
    h.u32("gemma4.attention.key_length", sp.hd_full as u32);
    h.u32("gemma4.attention.value_length", sp.hd_full as u32);
    h.u32("gemma4.attention.key_length_swa", sp.hd_swa as u32);
    h.u32("gemma4.attention.value_length_swa", sp.hd_swa as u32);
    h.f32("gemma4.attention.layer_norm_rms_epsilon", EPS);
    h.u32("gemma4.attention.sliding_window", sp.window as u32);
    h.u32("gemma4.attention.shared_kv_layers", sp.shared as u32);
    h.u32("gemma4.embedding_length_per_layer_input", sp.n_ple as u32);
    h.f32("gemma4.rope.freq_base", THETA_FULL as f32);
    h.f32("gemma4.rope.freq_base_swa", THETA_SWA as f32);
    h.u32("gemma4.rope.dimension_count", sp.hd_full as u32);
    h.u32("gemma4.rope.dimension_count_swa", sp.hd_swa as u32);
    h.f32("gemma4.final_logit_softcapping", cap);
    moe_tests::moe_keys(&mut h, w); // A20: the expert keys of a MoE spec (nothing for the dense ones)
    bools(&mut h, "gemma4.attention.sliding_window_pattern", &sp.swa);
    g4_vocab(&mut h);
    h.str("tokenizer.chat_template", TMPL_LARGE);
    h.write(w, path);
}

// ------------------------------------------------------------------ naive f64 reference

#[derive(Clone, Copy, Default)]
struct Wrong {
    /// a shared layer reads the cache of the layer before the right source
    wrong_shared_src: bool,
    no_v_norm: bool,
    scale_inv_sqrt: bool,
    /// K == V takes the normed and rotated k instead of the raw projection
    kv_eq_v_normed: bool,
    /// the global layers rotate every pair (no proportional rope_freqs)
    plain_global_rope: bool,
    no_ple: bool,
    no_out_scale: bool,
    no_window: bool,
    window_everywhere: bool,
    silu: bool,
    no_embed_scale: bool,
    no_final_cap: bool,
    no_post_attn: bool,
    no_post_ffn: bool,
    unweighted_k_norm: bool,
}

fn get<'a>(w: &'a [T], name: &str) -> &'a [f32] {
    &w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).data
}
fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum()).collect()
}
fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(a, w)| a / (ms + EPS as f64).sqrt() * *w as f64).collect()
}
fn rms_nw(x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().map(|a| a / (ms + EPS as f64).sqrt()).collect()
}
fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}
fn gelu(g: f64) -> f64 {
    0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh())
}

/// Logits of the last token in f64; only K and V go through f16 (the engine's cache).
fn reference(sp: &Spec, w: &[T], tokens: &[u32], wrong: Wrong) -> Vec<f64> {
    reference_cap(sp, w, tokens, wrong, CAP)
}

fn reference_cap(sp: &Spec, w: &[T], tokens: &[u32], wrong: Wrong, cap: f32) -> Vec<f64> {
    let (e, l_n, np) = (sp.n_embd, sp.n_layer(), sp.n_ple);
    let embd = get(w, "token_embd.weight");
    let v = vocab_len();
    let freqs = get(w, "rope_freqs.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); l_n];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let es = if wrong.no_embed_scale { 1.0 } else { (e as f32).sqrt() as f64 };
        let x0: Vec<f64> = embd[tk as usize * e..(tk as usize + 1) * e].iter().map(|&a| a as f64 * es).collect();
        // per-layer embedding inputs
        let mut ple_in = vec![0f64; l_n * np];
        if np > 0 && !wrong.no_ple {
            let tab = get(w, "per_layer_token_embd.weight");
            let proj = lin(&x0, get(w, "per_layer_model_proj.weight"), l_n * np);
            for l in 0..l_n {
                let pc: Vec<f64> = proj[l * np..(l + 1) * np].iter().map(|a| a / (e as f64).sqrt()).collect();
                let q = rms(&pc, get(w, "per_layer_proj_norm.weight"));
                for j in 0..np {
                    let row = tab[tk as usize * l_n * np + l * np + j] as f64 * (np as f64).sqrt() / 2f64.sqrt();
                    ple_in[l * np + j] = q[j] / 2f64.sqrt() + row;
                }
            }
        }
        let mut x = x0;
        for li in 0..l_n {
            let (hd, kvn) = (sp.hd(li), sp.kv(li));
            let (q_dim, kv_dim) = (sp.n_head * hd, kvn * hd);
            let group = sp.n_head / kvn;
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let theta = if sp.swa[li] { THETA_SWA } else { THETA_FULL };
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let fac = if sp.swa[li] || wrong.plain_global_rope { 1.0 } else { freqs[i] as f64 };
                        let ang = pos as f64 * theta.powf(-(2.0 * i as f64) / hd as f64) / fac;
                        let (sn, cs) = ang.sin_cos();
                        let (a, b) = (vec[h * hd + i], vec[h * hd + i + hd / 2]);
                        vec[h * hd + i] = a * cs - b * sn;
                        vec[h * hd + i + hd / 2] = a * sn + b * cs;
                    }
                }
            };
            let xn = rms(&x, p("attn_norm"));
            let mut q = lin(&xn, p("attn_q"), q_dim);
            for h in 0..sp.n_head {
                let n = rms(&q[h * hd..(h + 1) * hd], p("attn_q_norm"));
                q[h * hd..(h + 1) * hd].copy_from_slice(&n);
            }
            rot(&mut q, sp.n_head);
            if li < sp.n_own() {
                let raw_k = lin(&xn, p("attn_k"), kv_dim);
                let raw_v = if sp.kv_eq_v && !sp.swa[li] { raw_k.clone() } else { lin(&xn, p("attn_v"), kv_dim) };
                let mut k = raw_k.clone();
                for h in 0..kvn {
                    let n = if wrong.unweighted_k_norm { rms_nw(&k[h * hd..(h + 1) * hd]) } else { rms(&k[h * hd..(h + 1) * hd], p("attn_k_norm")) };
                    k[h * hd..(h + 1) * hd].copy_from_slice(&n);
                }
                rot(&mut k, kvn);
                let mut vv = if wrong.kv_eq_v_normed && sp.kv_eq_v && !sp.swa[li] { k.clone() } else { raw_v };
                if !wrong.no_v_norm {
                    for h in 0..kvn {
                        let n = rms_nw(&vv[h * hd..(h + 1) * hd]);
                        vv[h * hd..(h + 1) * hd].copy_from_slice(&n);
                    }
                }
                ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
                vs[li].push(vv.iter().map(|&a| round_f16(a)).collect());
            }
            let mut src = sp.src(li);
            if wrong.wrong_shared_src && src != li {
                // the wrong source must be a layer of the same kind (same head size) that owns a cache; a global layer has none other in these specs,
                // so only the sliding shared layers are read from a wrong layer (enough for the tooth)
                if let Some(alt) = (0..src).rev().find(|&j| j < sp.n_own() && sp.swa[j] == sp.swa[src]) {
                    src = alt;
                }
            }
            let windowed = !wrong.no_window && (sp.swa[li] || wrong.window_everywhere);
            let first = if windowed { (pos + 1).saturating_sub(sp.window) } else { 0 };
            let scale = if wrong.scale_inv_sqrt { 1.0 / (hd as f64).sqrt() } else { 1.0 };
            let mut att = vec![0f64; q_dim];
            for h in 0..sp.n_head {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[src][t][g * hd + d]).sum::<f64>() * scale).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (first..=pos).map(|t| ex[t - first] / z * vs[src][t][g * hd + d]).sum();
                }
            }
            let mut o = lin(&att, p("attn_output"), e);
            if !wrong.no_post_attn {
                o = rms(&o, p("post_attention_norm"));
            }
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gate = lin(&xn, p("ffn_gate"), sp.n_ff[li]);
            let up = lin(&xn, p("ffn_up"), sp.n_ff[li]);
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| if wrong.silu { g / (1.0 + (-g).exp()) } else { gelu(g) } * u).collect();
            let mut d = lin(&m, p("ffn_down"), e);
            if let Some(dd) = moe_tests::ref_combine(w, li, &x, &d) {
                d = dd; // A20: a MoE layer: post_ffw_norm_1(dense) + post_ffw_norm_2(experts)
            }
            if !wrong.no_post_ffn {
                d = rms(&d, p("post_ffw_norm"));
            }
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
            if np > 0 {
                let g: Vec<f64> = lin(&x, p("inp_gate"), np).iter().enumerate().map(|(j, &a)| gelu(a) * ple_in[li * np + j]).collect();
                let o = rms(&lin(&g, p("proj"), e), p("post_norm"));
                x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            }
            if !wrong.no_out_scale {
                let sc = p("layer_output_scale")[0] as f64;
                x.iter_mut().for_each(|a| *a *= sc);
            }
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, get(w, "output_norm.weight"));
            last = lin(&xn, embd, v);
            if !wrong.no_final_cap {
                last.iter_mut().for_each(|l| *l = cap as f64 * (*l / cap as f64).tanh());
            }
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    // ids of letters, byte tokens and the like (never a control token)
    (0..n as u32).map(|i| BYTE0 + (i * 37 + 11) % 250).collect()
}

fn run_both(path: &std::path::Path, tk: &[u32]) -> (Model, Session, Session) {
    let m = Model::load_with(path, false).expect("load the synthetic Gemma 4");
    assert!(m.g4.is_some());
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, tk.len() - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    (m, a, b)
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn check_against_the_reference(name: &str, sp: Spec, seed: u64) {
    let tk = toks(20);
    {
        let w = weights(&sp, seed);
        let path = tmp_path("g4-ref");
        write_model(&sp, &w, &path);
        let (_m, a, b) = run_both(&path, &tk);
        let _ = std::fs::remove_file(&path);
        let want = reference(&sp, &w, &tk, Wrong::default());
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let tol = 3e-3 * scale.max(1.0);
        let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
        eprintln!("{name}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})");
        assert!(d1 < tol && d2 < tol, "{name}: far from the reference: {d1} / {d2}");
        let mut cases: Vec<(&str, Wrong)> = vec![
            ("V norm", Wrong { no_v_norm: true, ..Default::default() }),
            ("attention scale 1/sqrt(d)", Wrong { scale_inv_sqrt: true, ..Default::default() }),
            ("proportional rope of the global layers", Wrong { plain_global_rope: true, ..Default::default() }),
            ("layer output scale", Wrong { no_out_scale: true, ..Default::default() }),
            ("sliding window", Wrong { no_window: true, ..Default::default() }),
            ("window only on local layers", Wrong { window_everywhere: true, ..Default::default() }),
            ("GeGLU", Wrong { silu: true, ..Default::default() }),
            ("embedding scale", Wrong { no_embed_scale: true, ..Default::default() }),
            ("post attention norm", Wrong { no_post_attn: true, ..Default::default() }),
            ("post FFN norm", Wrong { no_post_ffn: true, ..Default::default() }),
            ("K norm weight", Wrong { unweighted_k_norm: true, ..Default::default() }),
        ];
        if sp.shared > 0 {
            cases.push(("which layer a shared layer reads", Wrong { wrong_shared_src: true, ..Default::default() }));
            cases.push(("per-layer embeddings", Wrong { no_ple: true, ..Default::default() }));
        }
        if sp.kv_eq_v {
            cases.push(("K == V takes the raw projection", Wrong { kv_eq_v_normed: true, ..Default::default() }));
        }
        for (what, wr) in cases {
            let d = diff(&a.logits, &reference(&sp, &w, &tk, wr));
            eprintln!("  {name} / {what}: {d:.3e}");
            assert!(d > 3.0 * tol, "{name}: '{what}' is not detected (difference {d}, tolerance {tol})");
        }
    }
}

/// E-like (KV sharing, per-layer embeddings, doubled FFN) against the f64 reference, with a tooth for every feature.
#[test]
fn gemma4_e_like_matches_naive_f64_reference_and_sees_every_feature() {
    check_against_the_reference("E-like", e_like(), 5);
}

/// 12B-like (K == V on the global layers, 2 KV heads on the sliding ones) against the f64 reference; it also sees K == V taking the raw projection.
#[test]
fn gemma4_12b_like_matches_naive_f64_reference_and_sees_every_feature() {
    check_against_the_reference("12B-like", b_like(), 8);
}

/// Diagnostic of D246/D247: why is the 12B-like synthetic model 400 times farther from the f64 reference (1.29e-3) than the E-like one (3.35e-6)?
/// Hypothesis: the K and V caches go through f16 in the engine (values computed in f32) and in the reference (values computed in f64); an element that
/// lands on the other side of an f16 rounding boundary moves the logits by about 2^-11 of an element, which shows up as an isolated jump. If that is
/// the cause, most seeds give an error near 1e-6 and a few give about 1e-3 (the error is bimodal), for BOTH specs. Run:
/// `cargo test gemma4_error_by_seed -- --ignored --nocapture`.
#[test]
#[ignore]
fn gemma4_error_by_seed() {
    for (name, sp) in [("E-like", e_like()), ("12B-like", b_like())] {
        let tk = toks(20);
        let mut errs: Vec<f64> = Vec::new();
        for seed in 1u64..=24 {
            let w = weights(&sp, seed);
            let path = tmp_path("g4-seed");
            write_model(&sp, &w, &path);
            let (_m, a, _b) = run_both(&path, &tk);
            let _ = std::fs::remove_file(&path);
            errs.push(diff(&a.logits, &reference(&sp, &w, &tk, Wrong::default())));
        }
        let mut sorted = errs.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let big = errs.iter().filter(|e| **e > 1e-4).count();
        eprintln!("{name}: median {:.2e}, max {:.2e}, seeds above 1e-4: {big} of {} (sorted: {})", sorted[sorted.len() / 2], sorted[sorted.len() - 1], errs.len(), sorted.iter().map(|e| format!("{e:.1e}")).collect::<Vec<_>>().join(" "));
    }
}

/// The final logit soft cap, with a cap small enough to bite on the logits of the synthetic model (the real one is 30).
#[test]
fn gemma4_final_logit_softcap_is_applied() {
    let sp = e_like();
    let w = weights(&sp, 5);
    let path = tmp_path("g4-cap");
    write_model_cap(&sp, &w, &path, 1.5);
    let m = Model::load_with(&path, false).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(m.cfg.final_softcap, 1.5);
    let tk = toks(12);
    let mut s = m.new_session(32);
    m.forward_batch(&mut s, &tk, 0, true);
    let want = reference_cap(&sp, &w, &tk, Wrong::default(), 1.5);
    let d = diff(&s.logits, &want);
    let other = diff(&s.logits, &reference_cap(&sp, &w, &tk, Wrong { no_final_cap: true, ..Default::default() }, 1.5));
    assert!(d < 3e-3 * 1.5 && other > 0.05, "capped {d}, uncapped reference {other}");
}

/// Principle 1: the batched prefill is bit-identical to token by token (logits and KV bytes), and a shared layer owns no cache.
#[test]
fn gemma4_batch_equals_sequential_strict() {
    for (sp, seed) in [(e_like(), 33u64), (b_like(), 34)] {
        let w = weights(&sp, seed);
        let path = tmp_path("g4-batch");
        write_model(&sp, &w, &path);
        let tk = toks(23);
        let (m, a, b) = run_both(&path, &tk);
        let _ = std::fs::remove_file(&path);
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
        let (ka, va) = a.kv();
        let (kb, vb) = b.kv();
        for l in 0..sp.n_layer() {
            let n = tk.len() * sp.kv(l) * sp.hd(l);
            if l < sp.n_own() {
                assert_eq!(ka[l].len(), 64 * sp.kv(l) * sp.hd(l), "cache size of layer {l}");
                assert!(ka[l][..n] == kb[l][..n] && va[l][..n] == vb[l][..n], "KV differs in layer {l}");
                assert!(ka[l][..n].iter().any(|&x| x != 0), "layer {l} wrote no K");
            } else {
                assert!(ka[l].is_empty() && va[l].is_empty() && kb[l].is_empty(), "a shared layer must own no cache (layer {l})");
            }
        }
        assert!(m.g4.is_some() && !m.spec_supported() && !m.supports_kv_q8());
    }
}

/// A prefix cut and re-run (what the server does after a shorter match) gives the same logits as a clean run.
#[test]
fn gemma4_logits_after_a_cut_prefix_equal_a_clean_run() {
    let sp = e_like();
    let w = weights(&sp, 41);
    let path = tmp_path("g4-cut");
    write_model(&sp, &w, &path);
    let m = Model::load_with(&path, false).unwrap();
    let _ = std::fs::remove_file(&path);
    let tk = toks(18);
    let mut clean = m.new_session(64);
    m.forward_batch(&mut clean, &tk, 0, true);
    let mut cut = m.new_session(64);
    m.forward_batch(&mut cut, &toks(25), 0, false);
    m.forward_batch(&mut cut, &tk[10..], 10, true);
    assert!(clean.logits.iter().zip(&cut.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "the cache after a cut is not the clean one");
}

#[test]
fn gemma4_refusals_and_gates() {
    let sp = e_like();
    let w = weights(&sp, 3);
    let path = tmp_path("g4-gates");
    write_model(&sp, &w, &path);
    let m = Model::load_with(&path, false).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(m.gpu_view().is_err());
    let mut s = m.new_session(16);
    let mut out = Vec::new();
    assert!(m.forward_hidden(&mut s, &[BYTE0], 0, &mut out).is_err());
    assert_eq!(m.cfg.final_softcap, CAP);
    assert!(m.cfg.att_softcap == 0.0 && m.cfg.head_dim == 32 && m.cfg.n_layer == 6);

    // a file with experts but without the expert hyperparameters is refused with a clear message (a real MoE file loads: gemma4_moe_tests.rs)
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    h.u32("gemma4.block_count", 2);
    h.u32("gemma4.embedding_length", 32);
    h.u32("gemma4.expert_count", 128);
    g4_vocab(&mut h);
    let p2 = tmp_path("g4-moe");
    h.write(&[], &p2);
    let e = Model::load_with(&p2, false).err().expect("must be refused");
    let _ = std::fs::remove_file(&p2);
    assert!(e.contains("expert_used_count"), "{e}");

    // a shared layer whose source is of the other kind is refused (the pattern below puts a global layer where a local source is needed)
    let mut bad = e_like();
    bad.swa = vec![true, false, false, true, true, false];
    let wb = weights(&bad, 4);
    let p3 = tmp_path("g4-badshare");
    write_model(&bad, &wb, &p3);
    assert!(Model::load_with(&p3, false).is_err());
    let _ = std::fs::remove_file(&p3);
}

#[test]
fn gemma4_catalog_entries_say_their_state() {
    for (id, ram, ctx_k) in [("gemma4-e2b", 4u32, 128u32), ("gemma4-e4b", 8, 128), ("gemma4-12b", 16, 256)] {
        let e = crate::catalog::find(id).unwrap_or_else(|| panic!("{id} missing"));
        // the 12B: both engines are equally far from its float run (D529), and the owner took the mark off (2026-12-28)
        let verified = id == "gemma4-12b";
        assert_eq!(crate::catalog::native_state(e), if verified { "verified" } else { "experimental" }, "{id}");
        assert_eq!((e.license, e.non_commercial, e.min_ram_gb, e.ctx_k), ("Apache 2.0", false, ram, ctx_k), "{id}");
        assert!(e.sha256.len() == 64 && e.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
        assert!(e.url.starts_with("https://huggingface.co/unsloth/") && e.url.ends_with(e.file), "{id}");
        assert_eq!(e.desc.contains("EXPERIMENTAL"), !verified, "{id}: the state must be visible");
    }
}

// ------------------------------------------------------------------ the sliding buffer of the local layers (D245 draft)

/// A synthetic model whose sliding layers keep `window + chunk` rows (window 5): `chunk` is set after loading, as the production constant is.
fn load_with_chunk(sp: &Spec, w: &[T], chunk: usize) -> Model {
    let path = tmp_path("g4-ring");
    write_model(sp, w, &path);
    let mut m = Model::load_with(&path, false).expect("load");
    let _ = std::fs::remove_file(&path);
    m.g4.as_mut().unwrap().chunk = chunk;
    m
}

const RING_CTX: usize = 64;

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The sliding buffer gives, at every step, the very bits the full cache gives (the attention reads the same rows, only the addressing moves),
/// across several compactions, and it needs much less memory.
#[test]
fn gemma4_sliding_buffer_equals_the_full_cache_at_every_step() {
    for (sp, seed) in [(e_like(), 51u64), (b_like(), 52)] {
        let w = weights(&sp, seed);
        let full = load_with_chunk(&sp, &w, RING_CTX); // window + chunk >= ctx: no buffer
        let ring = load_with_chunk(&sp, &w, 8);
        let (mut a, mut b) = (full.new_session(RING_CTX), ring.new_session(RING_CTX));
        assert_eq!((a.g4_window, b.g4_window), (0, 5));
        assert!(b.kv_bytes() < a.kv_bytes() * 3 / 4, "the buffer must save memory: {} / {}", b.kv_bytes(), a.kv_bytes());
        let tk = toks(50);
        for (i, &t) in tk.iter().enumerate() {
            full.forward(&mut a, t, i, true);
            ring.forward(&mut b, t, i, true);
            assert!(bits_eq(&a.logits, &b.logits), "position {i}: the sliding buffer differs from the full cache");
        }
        assert!(b.g4_base() > 0, "the test never compacted");
        // the rows still held are the rows of the full cache, byte for byte
        let (ka, va) = a.kv();
        let (kb, vb) = b.kv();
        for l in 0..sp.n_own() {
            let kvd = sp.kv(l) * sp.hd(l);
            let (base, first) = if sp.swa[l] { (b.g4_base(), tk.len() - sp.window) } else { (0, 0) };
            for p in first..tk.len() {
                let (ra, rb) = (p * kvd..(p + 1) * kvd, (p - base) * kvd..(p - base + 1) * kvd);
                assert!(ka[l][ra.clone()] == kb[l][rb.clone()] && va[l][ra] == vb[l][rb], "layer {l} position {p}");
            }
        }
    }
}

/// Principle 1 with the buffer: a batch (cut inside into pieces of `chunk`) is bit-identical to token by token, and both hold the rows of the full cache.
#[test]
fn gemma4_batch_equals_sequential_with_the_sliding_buffer() {
    for (sp, seed) in [(e_like(), 61u64), (b_like(), 62)] {
        let w = weights(&sp, seed);
        let full = load_with_chunk(&sp, &w, RING_CTX);
        let ring = load_with_chunk(&sp, &w, 8);
        let tk = toks(47);
        let mut f = full.new_session(RING_CTX);
        full.forward_batch(&mut f, &tk, 0, true);
        let mut a = ring.new_session(RING_CTX);
        for (i, &t) in tk.iter().enumerate() {
            ring.forward(&mut a, t, i, i == tk.len() - 1);
        }
        let mut b = ring.new_session(RING_CTX);
        let mut i = 0;
        for chunk in [20usize, 3, 24] {
            ring.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
            i += chunk;
        }
        assert!(bits_eq(&a.logits, &b.logits) && bits_eq(&f.logits, &b.logits), "logits differ");
        let (kf, vf) = f.kv();
        for (name, x) in [("token by token", &a), ("batch", &b)] {
            let (kx, vx) = x.kv();
            for l in 0..sp.n_own() {
                let kvd = sp.kv(l) * sp.hd(l);
                let (base, first) = if sp.swa[l] { (x.g4_base(), tk.len() - sp.window) } else { (0, 0) };
                for p in first..tk.len() {
                    assert!(kf[l][p * kvd..(p + 1) * kvd] == kx[l][(p - base) * kvd..(p - base + 1) * kvd], "{name}: layer {l} position {p}");
                }
            }
            let _ = vx;
        }
        let _ = vf;
    }
}

/// A new sequence from position 0 on a session that was used (the sliding buffer had moved on) equals a fresh session.
#[test]
fn gemma4_a_new_sequence_on_a_used_session_equals_a_fresh_one() {
    let sp = e_like();
    let w = weights(&sp, 81);
    let ring = load_with_chunk(&sp, &w, 8);
    let mut used = ring.new_session(RING_CTX);
    ring.forward_batch(&mut used, &toks(50), 0, true);
    assert!(used.g4_base() > 0);
    let tk: Vec<u32> = toks(30).iter().map(|t| t + 7).collect();
    ring.forward_batch(&mut used, &tk, 0, true);
    let mut fresh = ring.new_session(RING_CTX);
    ring.forward_batch(&mut fresh, &tk, 0, true);
    assert!(bits_eq(&used.logits, &fresh.logits), "a used session answers differently from a fresh one");
    assert_eq!(used.g4_base(), fresh.g4_base());
}

/// The rewind rule: allowed while the sliding layers still hold the last `window - 1` positions before the cut; otherwise the answer is 0 and
/// the buffer starts over. After an allowed rewind the continuation equals a clean run on the full cache.
#[test]
fn gemma4_rewind_rule_and_continuation_after_a_cut() {
    let sp = e_like();
    let w = weights(&sp, 71);
    let full = load_with_chunk(&sp, &w, RING_CTX);
    let ring = load_with_chunk(&sp, &w, 8);
    let tk = toks(50);
    let mut b = ring.new_session(RING_CTX);
    ring.forward_batch(&mut b, &tk, 0, true);
    let base = b.g4_base();
    assert!(base > 20, "base {base}");
    // a cut far behind the base is refused and resets the buffer
    let mut early = ring.new_session(RING_CTX);
    ring.forward_batch(&mut early, &tk, 0, true);
    assert_eq!(early.g4_clamp_rewind(base - 1), 0);
    assert_eq!(early.g4_base(), 0);
    // the boundary: the last allowed cut is base + window - 1
    let mut edge = ring.new_session(RING_CTX);
    ring.forward_batch(&mut edge, &tk, 0, true);
    assert_eq!(edge.g4_clamp_rewind(base + sp.window - 2), 0, "one before the boundary");
    let mut edge = ring.new_session(RING_CTX);
    ring.forward_batch(&mut edge, &tk, 0, true);
    assert_eq!(edge.g4_clamp_rewind(base + sp.window - 1), base + sp.window - 1, "the boundary");
    // continuation after an allowed cut
    let cut = tk.len() - 2;
    assert!(cut >= base + sp.window - 1);
    assert_eq!(b.g4_clamp_rewind(cut), cut);
    let tail: Vec<u32> = (0..6).map(|i| BYTE0 + 100 + i).collect();
    ring.forward_batch(&mut b, &tail, cut, true);
    let mut f = full.new_session(RING_CTX);
    let mut seq = tk[..cut].to_vec();
    seq.extend(&tail);
    full.forward_batch(&mut f, &seq, 0, true);
    assert!(bits_eq(&f.logits, &b.logits), "the continuation after a cut differs from a clean run");
    // a session without the buffer never refuses
    let mut plain = full.new_session(RING_CTX);
    assert_eq!(plain.g4_clamp_rewind(3), 3);
}

// ------------------------------------------------------------------ real files

/// One load of a real Gemma 4 file: the chat prompt ids, batch == token by token (logits and KV of the owning layers), finite logits and a
/// short greedy reply to read. `BURITI_TEST_MODEL=... cargo test gemma4_real -- --ignored --nocapture`.
#[test]
#[ignore]
fn gemma4_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    assert!(m.g4.is_some());
    println!("loaded in {:.0} s", t0.elapsed().as_secs_f64());
    let ask = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "What is the capital of France? Answer in one short sentence.".into());
    // a77: the prompt ids with thinking on and off and the ids of the marks, to compare with `/apply-template` + `/tokenize` of llama-server
    // (`chat_template_kwargs {"enable_thinking": true|false}`), with and without a system message
    let lookup = |name: &str| m.tok.token_named(name);
    println!("G4T marks: <|think|> {:?} <|channel> {:?} <channel|> {:?} | read as <think> {:?} </think> {:?} | switch {} can_think {}", lookup("<|think|>"), lookup("<|channel>"), lookup("<channel|>"), lookup("<think>"), lookup("</think>"), m.tok.thinking_switch(), m.tok.can_think());
    for (name, conv) in [("c0", vec![msg("user", "Hello! What is 12345 + 678?")]), ("c1", vec![msg("system", "You are a pirate."), msg("user", "Hello! What is 12345 + 678?")]), ("c2", vec![msg("user", "a"), msg("assistant", "<think>why</think>b"), msg("user", "c")])] {
        for thinking in [true, false] {
            let ids = m.tok.chat_prompt_think(&conv, None, thinking);
            println!("G4T {name} thinking={thinking} ids {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
            println!("G4T {name} thinking={thinking} text {:?}", m.tok.render_all(&ids));
        }
    }
    // `BURITI_TEST_THINKING=1`: the reply below is generated from the thinking-on prompt (default: off, the prompt of before); `BURITI_TEST_NEW` = tokens (default 24)
    let thinking = std::env::var("BURITI_TEST_THINKING").is_ok_and(|v| v == "1");
    let n_new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let ids = m.tok.chat_prompt_think(&[msg("user", &ask)], None, thinking);
    println!("prompt ({} tokens, thinking {thinking}): {:?}", ids.len(), m.tok.render_all(&ids));
    let mut a = m.new_session(256);
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i == ids.len() - 1);
    }
    let mut b = m.new_session(256);
    let cut = [ids.len() / 3, ids.len() / 3 + 9.min(ids.len() / 3), ids.len()];
    let mut i = 0;
    for hi in cut {
        m.forward_batch(&mut b, &ids[i..hi], i, hi == ids.len());
        i = hi;
    }
    assert!(a.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let (ka, va) = a.kv();
    let (kb, vb) = b.kv();
    for l in 0..ka.len() {
        assert!(ka[l] == kb[l] && va[l] == vb[l], "KV differs in layer {l}");
    }
    println!("batch == token by token over {} tokens: logits and KV identical", ids.len());
    let t1 = std::time::Instant::now();
    let (mut pos, mut out) = (ids.len(), Vec::new());
    // a77: the raw ids of the reply (what the model writes when it thinks) and the text after the filter of the thought header
    let (mut raw, mut shown, mut filter) = (Vec::new(), String::new(), m.tok.gemma4_thought());
    for _ in 0..n_new.min(256usize.saturating_sub(ids.len() + 1)) {
        let next = b.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32;
        if m.tok.eos.contains(&next) {
            break;
        }
        raw.push(next);
        let piece = String::from_utf8_lossy(&m.tok.token_bytes(next)).into_owned();
        shown.push_str(&match filter.as_mut() {
            Some(f) => f.push(next, piece),
            None => piece,
        });
        out.extend(m.tok.token_bytes(next));
        m.forward(&mut b, next, pos, true);
        pos += 1;
    }
    println!("greedy reply ({:.0} s, measured under load): {:?}", t1.elapsed().as_secs_f64(), String::from_utf8_lossy(&out));
    println!("G4T reply ids {}", raw.iter().map(|i: &u32| i.to_string()).collect::<Vec<_>>().join(","));
    println!("G4T reply names {:?}", m.tok.render_all(&raw));
    println!("G4T reply shown {shown:?}");
}

// a20 G4VIS: images in the chat prompt and image vectors in the engine
#[path = "gemma4_vision_tests.rs"]
mod vision_tests;
// A20 draft: the 26B-A4B mixture of experts (synthetic model, f64 reference, batch == sequential, planted bugs)
#[path = "gemma4_moe_tests.rs"]
mod moe_tests;
// A21-S32: the engine at the real 12B head geometry (head dimensions 256 / 512, 16 query heads, a group of 16), large gate values
#[path = "gemma4_dims_tests.rs"]
mod dims_tests;

// ------------------------------------------------------------------ one thread against N threads (A20-THREADS-1)

/// The synthetic models of the "one thread equals N threads" test (`thread_tests.rs`): the E-like (KV sharing, per-layer embeddings) and the 12B-like
/// one, with the sliding buffer on (window 5, `chunk` 8, so a session of `RING_CTX` positions compacts the buffer several times).
pub(crate) fn thread_model(i: usize) -> Model {
    let sp = if i == 0 { e_like() } else { b_like() };
    load_with_chunk(&sp, &weights(&sp, 5), 8)
}

/// Positions of the sessions of the thread test (the sliding buffer is on in a session of this size).
pub(crate) const THREAD_CTX: usize = RING_CTX;
