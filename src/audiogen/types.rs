//! Contract of the audio generation (text to speech) feature (lead, 2026-12-22). Additive changes allowed.
//! Pipeline: text -> `tts::g2p` (Portuguese phonemes, fork D) -> model symbols -> ids (vocab.json of the model) -> ONNX graph
//! (`onnx::Session`) -> f32 waveform at the model's sample rate -> WAV bytes.

/// One synthesized piece of audio, mono, float samples in [-1, 1].
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// What the user asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakRequest {
    pub text: String,
    /// Voice id from the model's voice list (e.g. a name in the voices file).
    pub voice: String,
    /// 0.5 to 2.0, 1.0 = normal.
    pub speed: f32,
    /// BCP-47-ish language code of the text, e.g. "pt-BR".
    pub lang: String,
}

/// A voice offered by an audio model.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceInfo {
    pub id: String,
    pub label: String,
    /// "female", "male" or "" (shown as given by the model's own files; never guessed).
    pub gender: String,
}
