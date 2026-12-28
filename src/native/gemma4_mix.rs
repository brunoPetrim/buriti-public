//! Gemma 4 (E2B, E4B): one prompt with pictures AND sound clips (ROADMAP 62).
//!
//! The order comes from the marks `media_order` leaves in the text; a message without marks (one kind in it) keeps the place that kind has always had
//! here: pictures before the text, sound after it. Each piece becomes one block, with nothing between a block and the text next to it, as
//! llama.cpp b13683 does (`tools/mtmd/mtmd.cpp`: `<|image>` .. `<image|>` for `PROJECTOR_TYPE_GEMMA4V`, `<|audio>` .. `<audio|>` for
//! `PROJECTOR_TYPE_GEMMA4A`; `common/chat.cpp`, `concat_content_parts`: no newline before or after a marker).
//!
//! The two towers run one after the other (all pictures, then all clips), never interleaved, so the pages of only one of them are in use at a time.
//! **Not run on a real file.** Only synthetic tests (`gemma4_mix_tests.rs`), with stand-ins for the towers.

use sha2::{Digest, Sha256};

use super::{
    audio::{g4, AudioClip},
    tokenizer::{Tokenizer, IMAGE_MARKER},
    vision::{gemma4v, qwen3vl},
};
use crate::{
    engine::ChatMsg,
    image::ChatImage,
    media_order::{self, plant, Part, What},
};

type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);

/// The two towers, behind a trait so that the tests can run the whole path without a projector file.
pub(crate) trait MixEncoders {
    /// width of one vector (the same for both towers: the text model's)
    fn dim(&self) -> usize;
    fn image(&self, im: &ChatImage, cancel: Cancel) -> Result<Vec<f32>, String>;
    fn audio(&self, clip: &AudioClip, cancel: Cancel) -> Result<Vec<f32>, String>;
}

pub(crate) struct Towers<'a> {
    pub v: &'a gemma4v::G4Mmproj,
    pub a: &'a g4::G4Mmproj,
}

impl MixEncoders for Towers<'_> {
    fn dim(&self) -> usize {
        self.v.out_dim()
    }
    fn image(&self, im: &ChatImage, cancel: Cancel) -> Result<Vec<f32>, String> {
        let (w, h) = im.size.ok_or("the image has no size")?;
        gemma4v::encode(self.v, &im.tiles[0], w, h, Some(cancel))
    }
    fn audio(&self, clip: &AudioClip, cancel: Cancel) -> Result<Vec<f32>, String> {
        g4::encode(self.a, &clip.samples, Some(cancel))
    }
}

enum Media {
    Image(ChatImage),
    Audio(AudioClip),
}

/// One block of the prompt: `n` vectors.
struct Piece {
    media: Media,
    n: usize,
}

pub(crate) struct MixPrompt {
    /// position in the prompt of each vector, in order (pictures and sound together)
    pub slots: Vec<usize>,
    /// identifies the content of every piece, in prompt order; never 0
    pub key: u64,
    pieces: Vec<Piece>,
}

/// Error texts start with the kind they are about, so that the screen names the right one.
const ABOUT_AUDIO: &str = "audio: ";
const ABOUT_IMAGE: &str = "image: ";

/// (error code, what it is about, the reason) of an error of this file.
pub(crate) fn blame(e: &str) -> (&'static str, &'static str, &str) {
    match e.strip_prefix(ABOUT_AUDIO) {
        Some(why) => ("err_audio_invalid", "audio", why),
        None => ("err_img_process", "image", e.strip_prefix(ABOUT_IMAGE).unwrap_or(e)),
    }
}

fn without_marker(text: &str) -> String {
    let mut out = text.to_string();
    while out.contains(IMAGE_MARKER) {
        out = out.replace(IMAGE_MARKER, "");
    }
    out
}

fn key_of(pieces: &[Piece]) -> u64 {
    let mut h = Sha256::new();
    h.update(b"g4mix");
    for p in pieces {
        match &p.media {
            Media::Image(im) => {
                let (w, ht) = im.size.unwrap_or((0, 0));
                h.update(b"i");
                h.update((w as u64).to_le_bytes());
                h.update((ht as u64).to_le_bytes());
                for t in &im.tiles {
                    h.update(t);
                }
            }
            Media::Audio(_) if plant(3) => {}
            Media::Audio(c) => {
                h.update(b"a");
                h.update((c.samples.len() as u64).to_le_bytes());
                for s in c.samples.iter() {
                    h.update(s.to_le_bytes());
                }
            }
        }
    }
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()) | 1
}

/// The ids of a chat with both kinds, and where their vectors go.
pub(crate) fn build_prompt(tok: &Tokenizer, factor: usize, msgs: &[ChatMsg], images: &[ChatImage], clips: &[AudioClip]) -> Result<(Vec<u32>, MixPrompt), String> {
    let pad = tok.image_slot_id().ok_or("this model has no image format")?;
    let [begin, sound, end] = tok.gemma4_audio_marks().ok_or_else(|| format!("{ABOUT_AUDIO}this text model has no audio format (only Gemma 4)"))?;
    let mut n_image = Vec::with_capacity(images.len());
    for im in images {
        let (nx, ny) = qwen3vl::grid_of(im, msgs, factor).map_err(|e| format!("{ABOUT_IMAGE}{e}"))?;
        n_image.push(nx * ny);
    }
    g4::check_clips(msgs, clips).map_err(|e| format!("{ABOUT_AUDIO}{e}"))?;
    let n_audio: Vec<usize> = clips.iter().map(|c| g4::n_tokens(c.samples.len())).collect();

    // the messages with one `<__media__>` per piece, and what the k-th of them stands for
    let mut order: Vec<(What, usize)> = Vec::with_capacity(images.len() + clips.len());
    let mut clean = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let mut pics = (0..images.len()).filter(|&k| images[k].msg == i).peekable();
        let mut snds = (0..clips.len()).filter(|&k| clips[k].msg == i).peekable();
        if pics.peek().is_none() && snds.peek().is_none() {
            clean.push(ChatMsg { role: m.role.clone(), content: without_marker(&m.content) });
            continue;
        }
        let marked = media_order::split(&m.content);
        let parts: Vec<Part> = if marked.iter().any(|p| matches!(p, Part::Media(_))) {
            marked
        } else {
            let mut v: Vec<Part> = pics.clone().map(|_| Part::Media(What::Image)).collect();
            v.push(Part::Text(&m.content));
            v.extend(snds.clone().map(|_| Part::Media(What::Audio)));
            v
        };
        let lost = || format!("{ABOUT_IMAGE}the marks of message {i} do not match its attachments");
        let mut content = String::new();
        for p in parts {
            match p {
                Part::Text(t) => content.push_str(&without_marker(t)),
                Part::Media(what) => {
                    let k = match what {
                        What::Image => pics.next(),
                        What::Audio => snds.next(),
                    };
                    order.push((what, k.ok_or_else(lost)?));
                    content.push_str(IMAGE_MARKER);
                }
            }
        }
        if pics.next().is_some() || snds.next().is_some() {
            return Err(lost());
        }
        clean.push(ChatMsg { role: m.role.clone(), content });
    }
    if plant(1) {
        order.reverse(); // planted defect 1: the pieces change places
    }

    let expand = |k: usize| -> Vec<u32> {
        match order.get(k) {
            Some(&(What::Image, i)) => tok.qwen_vl_image_ids(n_image[i]).unwrap_or_default(),
            Some(&(What::Audio, i)) => {
                let mut ids = vec![begin];
                ids.extend(std::iter::repeat_n(sound, n_audio[i]));
                ids.push(end);
                ids
            }
            None => Vec::new(),
        }
    };
    let ids = tok.chat_prompt_images(&clean, Some(&expand));

    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == pad || t == sound).map(|(i, _)| i).collect();
    let mut pieces = Vec::with_capacity(order.len());
    let mut at = 0;
    for &(what, i) in &order {
        let (id, n, media) = match what {
            What::Image => (pad, n_image[i], Media::Image(images[i].clone())),
            What::Audio => (sound, n_audio[i], Media::Audio(clips[i].clone())),
        };
        // every block has to be whole, contiguous and of its own kind
        let block = slots.get(at..at + n).ok_or("the prompt has fewer media positions than expected")?;
        if block.iter().enumerate().any(|(j, &p)| p != block[0] + j || ids[p] != id) {
            return Err("the media positions of the prompt are not where they should be".into());
        }
        pieces.push(Piece { media, n });
        at += n;
    }
    if at != slots.len() {
        return Err(format!("the prompt has {} media positions, expected {at}", slots.len()));
    }
    Ok((ids, MixPrompt { slots, key: key_of(&pieces), pieces }))
}

impl MixPrompt {
    /// `slots.len() x dim` values, in the order of the positions. Pictures are encoded first, then the clips (one tower in use at a time).
    pub(crate) fn embeddings(&self, enc: &dyn MixEncoders, cancel: Cancel) -> Result<Vec<f32>, String> {
        let d = enc.dim();
        let mut out = vec![0f32; self.slots.len() * d];
        let mut written = 0; // vectors, for planted defect 2
        for what in [What::Image, What::Audio] {
            let mut start = 0;
            for p in &self.pieces {
                let at = if plant(2) { written } else { start };
                start += p.n;
                let (v, about) = match (&p.media, what) {
                    (Media::Image(im), What::Image) => (enc.image(im, cancel), ABOUT_IMAGE),
                    (Media::Audio(c), What::Audio) => (enc.audio(c, cancel), ABOUT_AUDIO),
                    _ => continue,
                };
                let v = v.map_err(|e| format!("{about}{e}"))?;
                if v.len() != p.n * d {
                    return Err(format!("{about}the encoder returned an unexpected number of vectors"));
                }
                out[at * d..(at + p.n) * d].copy_from_slice(&v);
                written += p.n;
            }
        }
        Ok(out)
    }
}

/// Chat with pictures and sound. As with pictures alone, no older message is dropped, and the answer gets what is left of the context as long as
/// that is at least 256 tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    model: &super::model::Model,
    towers: &Towers,
    gpu: Option<&super::Gpu>,
    sess: &mut super::model::Session,
    req: &crate::engine::ChatRequest,
    tx: &tokio::sync::mpsc::Sender<axum::body::Bytes>,
    constraint: Option<crate::grammar::Constraint>,
) {
    use super::{run, sse_error, Kind, Sampling, Stops};
    let ctx = sess.ctx();
    let want = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0), top_k: 20, top_p: 0.8, min_p: 0.0, repeat_penalty: 1.05, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
        .with(&req.sampling);
    let clips: Vec<AudioClip> = req.audios.iter().map(|a| AudioClip { msg: a.msg, samples: a.samples.as_slice().into() }).collect();
    match build_prompt(&model.tok, towers.v.factor(), &req.messages, &req.images, &clips) {
        Ok((prompt, mp)) if prompt.len() + want.min(256) < ctx => {
            let max_new = want.min(ctx - prompt.len() - 1);
            run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, Some(super::Media::G4Mix(&mp, towers)), gpu, constraint);
        }
        Ok((prompt, _)) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_ctx_over", &[], "The message with the image is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        }
        Err(e) => {
            let (code, what, why) = blame(&e);
            let _ = tx.blocking_send(sse_error(Kind::Chat, code, &[why], &format!("Failed to process the {what}: {why}"), Some("stop"), Some((0, 0))));
        }
    }
}
