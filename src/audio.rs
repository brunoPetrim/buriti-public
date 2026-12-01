//! Audio attachments of the chat (D99): the contract between the browser and the engines.
//!
//! The browser (Web Audio API) decodes WAV, MP3, OGG/Opus or M4A and resamples to 16 kHz mono; the server NEVER decodes
//! a compressed format. In `POST /api/chat` a user message may carry `"audios": ["<base64 WAV>"]`. Only one exact WAV
//! shape is accepted (the one `web/index.html` writes): a 44-byte header (`RIFF`, `WAVE`, one 16-byte `fmt ` chunk with
//! PCM, 1 channel, 16000 Hz, 16 bits, then one `data` chunk) and nothing after the samples. Audio is untrusted DATA:
//! the size is checked before decoding the base64. Nothing is stored: the history keeps only name, size, type and
//! duration (`history::AttachMeta`).

use serde_json::Value;

pub const SAMPLE_RATE: u32 = 16_000;
/// Longest accepted audio (also checked in the browser). 5 min = 9.6 MB of WAV, 12.8 MB in base64 (the body limit of
/// `/api/chat` is 16 MB).
pub const MAX_SECONDS: u32 = 300;
/// Shortest accepted audio: 0.1 s.
pub const MIN_SAMPLES: usize = SAMPLE_RATE as usize / 10;
pub const HEADER_LEN: usize = 44;
pub const MAX_SAMPLES: usize = MAX_SECONDS as usize * SAMPLE_RATE as usize;
pub const MAX_WAV_BYTES: usize = HEADER_LEN + MAX_SAMPLES * 2;
/// One audio per request in this version (as with images).
pub const MAX_AUDIOS_PER_REQUEST: usize = 1;
/// llama.cpp splits the audio of a Whisper-style encoder in windows of 30 s, and Voxtral turns each window (the last one
/// padded) into 187 vectors in llama.cpp b12606 (measured, D102: its projector pools the 1500 encoder frames in pairs before
/// stacking them by 4; Hugging Face does not pool and gets 375). Used to estimate the context an audio takes.
pub const CHUNK_SECONDS: u32 = 30;
pub const TOKENS_PER_CHUNK: u32 = 187;

/// What the active engine can do with audio.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioCaps {
    pub chunk_seconds: u32,
    pub tokens_per_chunk: u32,
    /// ISO 639-1 codes of the languages the model covers best (`general.languages` of the file); may be empty
    pub languages: Vec<String>,
}

impl AudioCaps {
    /// Context taken by an audio of `samples` samples (estimate used by the context check and by the UI meter).
    pub fn tokens(&self, samples: usize) -> usize {
        let chunk = (self.chunk_seconds.max(1) * SAMPLE_RATE) as usize;
        samples.div_ceil(chunk).max(1) * self.tokens_per_chunk as usize
    }
}

/// One audio of a message, already validated.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatAudio {
    /// index of the message (in `ChatRequest::messages`) the audio belongs to
    pub msg: usize,
    /// the WAV file exactly as received (16 kHz mono 16-bit PCM)
    pub wav: Vec<u8>,
    /// the samples in [-1, 1) (i16 / 32768)
    pub samples: Vec<f32>,
}

fn invalid(detail: impl Into<String>) -> String {
    let d: String = detail.into();
    crate::errcode::coded("err_audio_invalid", &[], format!("invalid audio: {d}"))
}

pub fn msg_unsupported() -> String {
    crate::errcode::coded(
        "err_audio_unsupported",
        &[],
        "The active model or engine does not accept audio. Voxtral Mini does, on the llama.cpp engine or on Buriti's own engine on the CPU.",
    )
}

fn msg_too_long() -> String {
    let min = (MAX_SECONDS / 60).to_string();
    crate::errcode::coded("err_audio_long", &[&min], format!("The audio is too long (limit of {min} minutes)."))
}

/// Strict parse of the one accepted WAV shape; returns the samples.
pub fn parse_wav(w: &[u8]) -> Result<Vec<f32>, String> {
    if w.len() > MAX_WAV_BYTES {
        return Err(msg_too_long());
    }
    if w.len() < HEADER_LEN {
        return Err(invalid("shorter than a WAV header"));
    }
    let u16le = |o: usize| u16::from_le_bytes([w[o], w[o + 1]]);
    let u32le = |o: usize| u32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]]);
    if &w[0..4] != b"RIFF" || &w[8..16] != b"WAVEfmt " || &w[36..40] != b"data" {
        return Err(invalid("not a plain RIFF/WAVE file"));
    }
    if u32le(4) as usize != w.len() - 8 || u32le(40) as usize != w.len() - HEADER_LEN {
        return Err(invalid("the sizes in the header do not match the file"));
    }
    if u32le(16) != 16 || u16le(20) != 1 || u16le(22) != 1 || u32le(24) != SAMPLE_RATE || u32le(28) != SAMPLE_RATE * 2 || u16le(32) != 2 || u16le(34) != 16 {
        return Err(invalid("expected 16 kHz mono 16-bit PCM"));
    }
    let data = &w[HEADER_LEN..];
    if data.len() % 2 != 0 {
        return Err(invalid("odd number of bytes in the samples"));
    }
    if data.len() / 2 < MIN_SAMPLES {
        return Err(crate::errcode::coded("err_audio_short", &[], "The audio is too short."));
    }
    Ok(data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

/// Standard base64 (RFC 4648) with padding, for the request to llama-server.
pub fn b64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

/// Strict decode of a base64 WAV; the length of the text is checked before allocating.
fn decode_b64(s: &str) -> Result<Vec<u8>, String> {
    if s.len() > MAX_WAV_BYTES.div_ceil(3) * 4 {
        return Err(msg_too_long());
    }
    if s.is_empty() || s.len() % 4 != 0 {
        return Err(invalid("the base64 length is wrong"));
    }
    let pad = s.bytes().rev().take(2).take_while(|&c| c == b'=').count();
    crate::image::b64_decode_exact(s, s.len() / 4 * 3 - pad).map_err(|_| invalid("not valid base64"))
}

/// Reads `messages[i].audios` of the `/api/chat` body. `caps` = what the active engine accepts (`None` = no audio).
/// Without any audio in the body the result is empty (and `caps` is not required).
pub fn parse_request_audios(messages: &Value, caps: Option<&AudioCaps>) -> Result<Vec<ChatAudio>, String> {
    let Some(arr) = messages.as_array() else { return Ok(vec![]) };
    let mut out: Vec<ChatAudio> = Vec::new();
    for (mi, m) in arr.iter().enumerate() {
        let Some(audios) = m.get("audios") else { continue };
        let Some(audios) = audios.as_array() else { return Err(invalid("`audios` must be a list")) };
        if audios.is_empty() {
            continue;
        }
        if caps.is_none() {
            return Err(msg_unsupported());
        }
        if m.get("role").and_then(Value::as_str) != Some("user") {
            return Err(invalid("audio is only accepted in user messages"));
        }
        for a in audios {
            if out.len() >= MAX_AUDIOS_PER_REQUEST {
                return Err(crate::errcode::coded("err_audio_one", &[], "Only one audio per request is allowed."));
            }
            let s = a.as_str().ok_or_else(|| invalid("an audio is not base64 text"))?;
            let wav = decode_b64(s)?;
            let samples = parse_wav(&wav)?;
            out.push(ChatAudio { msg: mi, wav, samples });
        }
    }
    Ok(out)
}

/// A WAV of the accepted shape from i16 samples (tests only).
#[cfg(test)]
pub fn wav_from_samples(samples: &[i16]) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut w = Vec::with_capacity(HEADER_LEN + data as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    w.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn caps() -> AudioCaps {
        AudioCaps { chunk_seconds: CHUNK_SECONDS, tokens_per_chunk: TOKENS_PER_CHUNK, languages: vec![] }
    }

    fn good() -> Vec<u8> {
        let mut s = vec![0i16; MIN_SAMPLES];
        s[0] = i16::MIN;
        s[1] = i16::MAX;
        s[2] = 16384;
        wav_from_samples(&s)
    }

    fn code(r: Result<Vec<f32>, String>) -> String {
        crate::errcode::code_of(&r.unwrap_err()).unwrap()
    }

    #[test]
    fn samples_are_scaled_from_i16() {
        let s = parse_wav(&good()).unwrap();
        assert_eq!(s.len(), MIN_SAMPLES);
        assert_eq!(&s[..4], &[-1.0, 32767.0 / 32768.0, 0.5, 0.0]);
    }

    #[test]
    fn every_header_field_is_checked() {
        let w = good();
        // each of these bytes belongs to a field that must be exactly right: changing it has to be refused
        for off in [0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 36, 40] {
            let mut bad = w.clone();
            bad[off] ^= 1;
            assert_eq!(code(parse_wav(&bad)), "err_audio_invalid", "byte {off}");
        }
        // truncated, with trailing bytes, header only, empty
        assert_eq!(code(parse_wav(&w[..w.len() - 2])), "err_audio_invalid");
        let mut long = w.clone();
        long.extend_from_slice(&[0, 0]);
        assert_eq!(code(parse_wav(&long)), "err_audio_invalid");
        assert_eq!(code(parse_wav(&w[..43])), "err_audio_invalid");
        assert_eq!(code(parse_wav(&[])), "err_audio_invalid");
        // odd number of data bytes with consistent sizes
        let mut odd = w.clone();
        odd.push(0);
        let (riff, data) = ((odd.len() - 8) as u32, (odd.len() - 44) as u32);
        odd[4..8].copy_from_slice(&riff.to_le_bytes());
        odd[40..44].copy_from_slice(&data.to_le_bytes());
        assert_eq!(code(parse_wav(&odd)), "err_audio_invalid");
    }

    #[test]
    fn duration_limits() {
        assert_eq!(code(parse_wav(&wav_from_samples(&vec![0; MIN_SAMPLES - 1]))), "err_audio_short");
        assert_eq!(code(parse_wav(&wav_from_samples(&[]))), "err_audio_short");
        assert_eq!(parse_wav(&wav_from_samples(&vec![0; MAX_SAMPLES])).unwrap().len(), MAX_SAMPLES);
        assert_eq!(code(parse_wav(&wav_from_samples(&vec![0; MAX_SAMPLES + 1]))), "err_audio_long");
        // a text longer than the largest WAV is refused before decoding
        let huge = "A".repeat(MAX_WAV_BYTES.div_ceil(3) * 4 + 4);
        let e = parse_request_audios(&json!([{ "role": "user", "content": "", "audios": [huge] }]), Some(&caps())).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).unwrap(), "err_audio_long");
    }

    #[test]
    fn base64_encode_matches_the_strict_decoder() {
        for n in 0..70usize {
            let data: Vec<u8> = (0..n).map(|i| (i * 37 + n) as u8).collect();
            assert_eq!(crate::image::b64_decode_exact(&b64_encode(&data), n).unwrap(), data, "{n}");
        }
        assert_eq!(b64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(b64_encode(b"fo"), "Zm8=");
    }

    #[test]
    fn request_parsing_accepts_valid_and_rejects_the_rest() {
        let w = good();
        let b = b64_encode(&w);
        let ok = json!([{ "role": "assistant", "content": "a" }, { "role": "user", "content": "x", "audios": [b] }]);
        let r = parse_request_audios(&ok, Some(&caps())).unwrap();
        assert_eq!((r.len(), r[0].msg, r[0].samples.len()), (1, 1, MIN_SAMPLES));
        assert_eq!(r[0].wav, w);
        // no audio: nothing is required of the engine
        assert!(parse_request_audios(&json!([{ "role": "user", "content": "x" }]), None).unwrap().is_empty());
        assert!(parse_request_audios(&json!([{ "role": "user", "content": "x", "audios": [] }]), None).unwrap().is_empty());
        let bad = |v: Value, c: Option<&AudioCaps>| crate::errcode::code_of(&parse_request_audios(&v, c).unwrap_err()).unwrap();
        let c = caps();
        assert_eq!(bad(ok.clone(), None), "err_audio_unsupported");
        assert_eq!(bad(json!([{ "role": "assistant", "content": "x", "audios": [b] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "system", "content": "x", "audios": [b] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": b }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": [5] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": [""] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": ["abc"] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": ["ab*="] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": [b64_encode(b"not a wav at all, just text bytes here....")] }]), Some(&c)), "err_audio_invalid");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": [b, b] }]), Some(&c)), "err_audio_one");
        assert_eq!(bad(json!([{ "role": "user", "content": "x", "audios": [b] }, { "role": "user", "content": "y", "audios": [b] }]), Some(&c)), "err_audio_one");
    }

    #[test]
    fn context_estimate_counts_whole_windows() {
        let c = caps();
        let s = SAMPLE_RATE as usize;
        assert_eq!(c.tokens(MIN_SAMPLES), 187);
        assert_eq!(c.tokens(30 * s), 187);
        assert_eq!(c.tokens(30 * s + 1), 374);
        assert_eq!(c.tokens(MAX_SAMPLES), 1870);
    }
}
