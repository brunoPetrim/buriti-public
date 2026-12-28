//! Prompts with audio for the own engine (D100): the token ids, the positions that receive audio embeddings, a content
//! key for the KV cache (all audio positions carry the same `[AUDIO]` id) and the embeddings themselves.
//!
//! Two formats:
//! - **chat** (what llama.cpp's server builds): the audio goes before the text of its message,
//!   `<s>[INST][BEGIN_AUDIO]<audio…>text[/INST]`;
//! - **transcription** (Mistral's `mistral-common`): `<s>[INST][BEGIN_AUDIO]<audio…>[/INST]lang:xx[TRANSCRIBE]`.

use std::sync::Arc;

use sha2::{Digest, Sha256};

use super::{
    encoder::{self, EncodeOpts, Pooling},
    mel,
    mmproj::AudioMmproj,
};
use crate::{
    engine::ChatMsg,
    media_order::{place, Usual},
    native::tokenizer::{Tokenizer, IMAGE_MARKER},
};

/// Longest audio accepted per request (all clips together): the model card's limit for transcription.
pub const MAX_AUDIO_SAMPLES: usize = 30 * 60 * mel::SAMPLE_RATE;

/// One attached clip: 16 kHz mono f32 samples, belonging to the message `msg`.
#[derive(Clone)]
pub struct AudioClip {
    pub msg: usize,
    pub samples: Arc<[f32]>,
}

pub struct AudioPrompt {
    /// position (in the prompt) of every audio vector, in order
    pub slots: Vec<usize>,
    /// identifies the audio content; 0 is never a valid key
    pub key: u64,
    clips: Vec<AudioClip>,
    pooling: Pooling,
}

/// Audio tokens a clip of `n_samples` takes in the prompt (without the `[BEGIN_AUDIO]` marker).
pub fn n_audio_tokens(m: &AudioMmproj, n_samples: usize, pooling: Pooling) -> usize {
    mel::n_chunks(n_samples) * encoder::tokens_per_chunk(m, pooling)
}

/// 64 bits of the SHA-256 of the clips (message and samples) and of the pooling mode.
pub fn audio_key(clips: &[AudioClip], pooling: Pooling) -> u64 {
    let mut h = Sha256::new();
    h.update([b'a', pooling as u8]); // never equal to an image key of the same bytes
    for c in clips {
        h.update((c.msg as u64).to_le_bytes());
        h.update((c.samples.len() as u64).to_le_bytes());
        for s in c.samples.iter() {
            h.update(s.to_le_bytes());
        }
    }
    let d = h.finalize();
    u64::from_le_bytes(d[..8].try_into().unwrap()) | 1
}

fn check(clips: &[AudioClip]) -> Result<(), String> {
    if clips.is_empty() {
        return Err("no audio to process".into());
    }
    if clips.iter().any(|c| c.samples.is_empty()) {
        return Err("the audio is empty".into());
    }
    let total = clips.iter().fold(0usize, |a, c| a.saturating_add(c.samples.len()));
    if total > MAX_AUDIO_SAMPLES {
        return Err("the audio is longer than 30 minutes".into());
    }
    Ok(())
}

fn finish(ids: Vec<u32>, audio_id: u32, want: usize, clips: Vec<AudioClip>, pooling: Pooling) -> Result<(Vec<u32>, AudioPrompt), String> {
    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == audio_id).map(|(i, _)| i).collect();
    if slots.len() != want {
        return Err(format!("the prompt has {} audio positions, expected {want}", slots.len()));
    }
    Ok((ids, AudioPrompt { slots, key: audio_key(&clips, pooling), clips, pooling }))
}

const NO_FORMAT: &str = "this text model has no audio format (only Voxtral)";

/// Chat prompt. The audio goes where `media_order` marked it (`/v1`), or before the text of its message; a `<__media__>` typed by the user is removed.
pub fn build_chat_prompt(tok: &Tokenizer, m: &AudioMmproj, msgs: &[ChatMsg], clips: &[AudioClip], pooling: Pooling) -> Result<(Vec<u32>, AudioPrompt), String> {
    let marks = tok.audio_marks().ok_or(NO_FORMAT)?;
    check(clips)?;
    if clips.iter().any(|c| msgs.get(c.msg).is_none_or(|m| m.role != "user")) {
        return Err("the audio does not point to a user message".into());
    }
    let mut order = clips.to_vec();
    order.sort_by_key(|c| c.msg); // the k-th marker of the prompt is the k-th clip in message order
    let clean: Vec<ChatMsg> = msgs
        .iter()
        .enumerate()
        .map(|(i, msg)| {
            let n = order.iter().filter(|c| c.msg == i).count();
            ChatMsg { role: msg.role.clone(), content: place(&msg.content, n, IMAGE_MARKER, Usual::Before) }
        })
        .collect();
    let expand = |k: usize| -> Vec<u32> {
        let Some(c) = order.get(k) else { return Vec::new() };
        let mut ids = vec![marks.begin];
        ids.extend(std::iter::repeat_n(marks.audio, n_audio_tokens(m, c.samples.len(), pooling)));
        ids
    };
    let ids = tok.chat_prompt_images(&clean, Some(&expand));
    let want = order.iter().map(|c| n_audio_tokens(m, c.samples.len(), pooling)).sum();
    finish(ids, marks.audio, want, order, pooling)
}

/// Transcription prompt (`language`: two-letter code, or `None` to let the model detect it). Greedy decoding
/// (temperature 0) is what Mistral recommends for it.
pub fn build_transcription_prompt(tok: &Tokenizer, m: &AudioMmproj, samples: Arc<[f32]>, language: Option<&str>, pooling: Pooling) -> Result<(Vec<u32>, AudioPrompt), String> {
    let marks = tok.audio_marks().ok_or(NO_FORMAT)?;
    let clips = vec![AudioClip { msg: 0, samples }];
    check(&clips)?;
    if language.is_some_and(|l| l.len() != 2 || !l.bytes().all(|b| b.is_ascii_lowercase())) {
        return Err("the transcription language must be a two-letter code".into());
    }
    let n = n_audio_tokens(m, clips[0].samples.len(), pooling);
    let mut audio = vec![marks.begin];
    audio.extend(std::iter::repeat_n(marks.audio, n));
    let ids = tok.transcription_prompt(&audio, language).ok_or(NO_FORMAT)?;
    finish(ids, marks.audio, n, clips, pooling)
}

impl AudioPrompt {
    /// Embeddings of all audio positions (`slots.len() × proj_dim`), in the order of the positions. Runs the encoder
    /// (tens of seconds per 30 s chunk on a small CPU), so call it only when an audio position has to be computed.
    pub fn embeddings(&self, m: &AudioMmproj, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(self.slots.len() * m.hp.proj_dim);
        for c in &self.clips {
            out.extend(encoder::encode(m, &c.samples, EncodeOpts { pooling: self.pooling, cancel, ..Default::default() })?);
        }
        if out.len() != self.slots.len() * m.hp.proj_dim {
            return Err("the audio encoder returned an unexpected number of vectors".into());
        }
        Ok(out)
    }
}
