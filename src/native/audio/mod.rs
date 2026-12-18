//! Audio input in the own engine: Voxtral Mini 3B 2507 (D100). CPU only, connected to the chat (D102). **Not yet validated
//! against llama.cpp.** The transcription prompt and the GPU refusal have no caller yet (hence the `allow(dead_code)`).
//!
//! The whole path, for whoever wires it:
//! 1. `AudioMmproj::open(<mmproj>.gguf)`; check `hp.proj_dim == model.cfg.n_embd` and call `refuse_gpu` if the text
//!    model runs on the GPU;
//! 2. `build_chat_prompt(&model.tok, &mmproj, &msgs, &clips, Pooling::default())` gives the token ids and an
//!    `AudioPrompt` (`slots`, `key`), the audio equivalent of `vision::prompt::ImagePrompt`;
//! 3. `AudioPrompt::embeddings(&mmproj, cancel)` gives `slots.len() × proj_dim` values, which go into
//!    `Model::forward_batch_embd` at `slots`. The KV cache of audio positions is only reusable with the same `key`.
//!
//! Input contract: 16 kHz mono f32 samples in -1..1 (16-bit PCM divided by 32768). Decoding and resampling happen
//! outside the engine. Languages stated by the model card: English, French, German, Spanish, Italian, Portuguese, Dutch
//! and Hindi.
#![allow(dead_code, unused_imports)]

pub mod encoder;
pub mod g4;
pub mod mel;
pub mod mmproj;
pub mod prompt;

#[cfg(test)]
mod tests;

pub use encoder::{encode, EncodeOpts, Pooling};
pub use mmproj::AudioMmproj;
pub use prompt::{build_chat_prompt, build_transcription_prompt, n_audio_tokens, AudioClip, AudioPrompt, MAX_AUDIO_SAMPLES};

/// The encoder injects its vectors into the CPU forward pass only.
pub fn refuse_gpu(model_on_gpu: bool) -> Result<(), String> {
    if model_on_gpu {
        return Err("audio input works on the CPU only; choose the CPU as processor".into());
    }
    Ok(())
}

#[cfg(test)]
mod g4_tests;
