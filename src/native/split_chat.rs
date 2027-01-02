//! Chat through a model split between computers (round a23, ROADMAP item 77): the generation loop of `run` in `mod.rs` for the case
//! where the forward pass is `pipeline_run::Pipeline` (stages on this computer and on helpers) instead of one `Model`.
//!
//! It is a CHILD of `native` so it can use the sampler, the SSE helpers and the stop filter of the engine as they are: the sampling
//! order, the stop texts, the first-space rule, the usage block and the error chunks are the same code, so a greedy answer is the
//! one the whole model gives. What it does NOT do (on purpose, said to the caller as `err_split_unsupported`): images, audio,
//! constrained output (`response_format`), tool-call formats of Harmony (gpt-oss does not run as a stage anyway), `logprobs`,
//! speculative decoding and the draft model. The history is cut by dropping the oldest messages when it does not fit the context, as
//! the engine does.
//!
//! A stage that fails (a helper that left) ends the answer with an error chunk that names the computer; the split is marked broken.

use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use tokio::sync::mpsc;

use super::{receiver_stream, sample, sse_error, sse_logprobs, Kind, Rng, Sampling};
use crate::{
    engine::{ByteStream, ChatMsg, ChatRequest},
    pipeline_run::Split,
};

/// Test-only planted defects (`BURITI_PLANT_A23_SPLITCHAT=<n>`): 1 the stop of the split is not looked at, 2 the penalties see no recent tokens.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_SPLITCHAT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// The answer of `NativeEngine::chat` while a split is active.
pub(super) fn answer(split: Arc<Split>, req: ChatRequest) -> Result<ByteStream, String> {
    if !req.images.is_empty() || !req.audios.is_empty() || req.constraint.is_some() || req.sampling.logprobs.is_some() {
        return Err(crate::errcode::coded("err_split_unsupported", &[], "A model split across computers answers plain text only for now (no images, audio, forced output format or log-probabilities)."));
    }
    let (tx, rx) = mpsc::channel::<Bytes>(64);
    tokio::task::spawn_blocking(move || {
        generate(&split, &req, &tx);
        let _ = tx.blocking_send(Bytes::from_static(b"data: [DONE]\n\n"));
    });
    Ok(receiver_stream(rx))
}

fn send_failure(tx: &mpsc::Sender<Bytes>, coded: &str, usage: (usize, usize)) {
    let (code, args, en) = crate::errcode::parse(coded).unwrap_or_else(|| ("err_stage_local".to_string(), vec![coded.to_string()], coded.to_string()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let _ = tx.blocking_send(sse_error(Kind::Chat, &code, &refs, &en, Some("stop"), Some(usage)));
}

fn generate(split: &Split, req: &ChatRequest, tx: &mpsc::Sender<Bytes>) {
    if let Some(b) = split.broken() {
        send_failure(tx, &b, (0, 0));
        return;
    }
    // one answer at a time: the KV caches of the stages belong to one conversation
    let mut pipe = split.pipe.lock().unwrap_or_else(|e| e.into_inner());
    if tx.is_closed() {
        return;
    }
    let tok = &split.first.model().tok;
    let ctx = pipe.ctx;
    let max_new = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0), top_k: 20, top_p: 0.8, min_p: 0.0, repeat_penalty: 1.05, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }.with(&req.sampling);

    // the prompt; when it does not fit the context the oldest messages go (the last one stays), as in `generate`
    let mut msgs: Vec<ChatMsg> = req.messages.clone();
    let thinking = req.sampling.enable_thinking.unwrap_or_else(|| tok.thinking_default()); // a77: the default is per model (off for Gemma 4)
    let truncate = req.sampling.truncate_history_thinking.unwrap_or(false);
    let effort = req.sampling.reasoning_effort.as_deref();
    let mut prompt = tok.chat_prompt_full(&msgs, None, thinking, truncate, effort);
    while prompt.len() + max_new > ctx && msgs.len() > 1 {
        let drop_at = if msgs[0].role == "system" && msgs.len() > 2 { 1 } else { 0 };
        msgs.remove(drop_at);
        prompt = tok.chat_prompt_full(&msgs, None, thinking, truncate, effort);
    }
    if prompt.len() + 1 >= ctx {
        let _ = tx.blocking_send(sse_error(Kind::Chat, "err_ctx_short", &[], "The message is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        return;
    }

    let t0 = Instant::now();
    let reused = pipe.committed.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
    let stopped = || tx.is_closed() || (split.cancel.load(std::sync::atomic::Ordering::SeqCst) && !plant(1));
    let mut logits = match pipe.prefill_until(&prompt, &stopped) {
        Ok(Some(l)) => l,
        Ok(None) => return, // the client left or the split was stopped during the prompt: nothing to say
        Err(e) => {
            if e.machine().is_some() {
                split.mark_broken(e.message());
            }
            send_failure(tx, &e.message(), (prompt.len(), 0));
            return;
        }
    };
    let prefill = t0.elapsed().as_secs_f32();

    let mut rng = match sampling.seed {
        Some(s) => Rng::from_seed(s),
        None => Rng::new(),
    };
    let mut utf8 = super::Utf8Stream::default();
    let mut started = false;
    let t1 = Instant::now();
    let mut generated = 0usize;
    let mut finish = "length";
    let mut stopper = super::stopper::Stopper::new(&req.stop, None);

    while generated < max_new && pipe.committed.len() < ctx {
        if tx.is_closed() || (split.cancel.load(std::sync::atomic::Ordering::SeqCst) && !plant(1)) {
            finish = "cancelled";
            break;
        }
        let recent_from = pipe.committed.len().saturating_sub(64);
        let recent: &[u32] = if plant(2) { &[] } else { &pipe.committed[recent_from..] };
        let next = sample(&mut logits, recent, sampling, &mut rng);
        if tok.eos.contains(&next) {
            finish = "stop";
            break;
        }
        generated += 1;
        let mut text = utf8.push(&tok.token_bytes(next));
        if !started && !text.is_empty() {
            started = true;
            if tok.strips_first_space() {
                if let Some(rest) = text.strip_prefix(' ') {
                    text = rest.to_string();
                }
            }
        }
        let (out, hit) = stopper.push(&text);
        if !out.is_empty() && tx.blocking_send(sse_logprobs(Kind::Chat, &out, None, None, None)).is_err() {
            finish = "cancelled";
            break;
        }
        if hit {
            finish = "stop";
            break;
        }
        match pipe.decode(next) {
            Ok(l) => logits = l,
            Err(e) => {
                if e.machine().is_some() {
                    split.mark_broken(e.message());
                }
                send_failure(tx, &e.message(), (prompt.len(), generated));
                return;
            }
        }
    }
    let gen = t1.elapsed().as_secs_f32();
    if finish != "cancelled" {
        let rest = stopper.flush();
        if !rest.is_empty() {
            let _ = tx.blocking_send(sse_logprobs(Kind::Chat, &rest, None, None, None));
        }
        let _ = tx.blocking_send(sse_logprobs(Kind::Chat, "", Some(finish), Some((prompt.len(), generated)), None));
    }
    let tps = generated as f32 / gen.max(0.001);
    {
        let mut st = split.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.answers += 1;
        if generated >= 2 {
            st.last_tokens_per_s = Some(tps as f64);
        }
    }
    eprintln!("[split] prompt: {} new tokens ({reused} reused) in {prefill:.1}s | generation: {generated} tokens in {gen:.1}s ({tps:.2} tok/s) over {} stages", prompt.len() - reused, pipe.stages.len());
}

#[cfg(test)]
#[path = "split_chat_tests.rs"]
mod tests;
