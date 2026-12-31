
// ------------------------------------------------------------------------------------------------------------------------
// Appended by Buriti's CI (tools/ci-tinyasr.js, from tools/ci-tinyasr/probe.rs) AFTER every file of the library was checked
// against its SHA-256. Nothing above this line is changed. The library keeps its model private; this module only calls it.
pub mod buriti_probe {
    use alloc::string::String;
    use alloc::vec::Vec;

    pub struct Out {
        pub version: u32,
        pub language: String,
        pub frames: usize,
        pub width: usize,
        pub enc: Vec<f32>,
        pub tokens: Vec<u32>,
        pub token_frames: Vec<u32>,
        pub pieces: Vec<String>,
        pub text: String,
    }

    /// ONE piece of audio exactly as given (no voice detection, no silence added, no end-of-turn head): the full-context
    /// encoder, then the search (`beam` 1 = greedy), then the text of the piece as `file.rs` writes it when the audio ends
    /// inside a sentence: words, a capital on the first, quote marks.
    pub fn run(tzf: &[u8], audio: &[f32], lang: &str, beam: usize) -> Result<Out, String> {
        let m = crate::model::Model::from_bytes(tzf).map_err(String::from)?;
        let codes: Vec<&str> = m.langs.iter().map(|l| l.code.as_str()).collect();
        let k = crate::one_lang(&codes, lang)?;
        let (enc, frames) = m.encode_audio(audio, k).ok_or_else(|| String::from("the clip is too short"))?;
        let toks = m.search(&enc, frames, k, beam, false, None);
        let mut ws = crate::text::words(&m.pieces, &toks, 0.0);
        if let Some(w) = ws.first_mut() {
            w.w = crate::text::cap(&w.w);
        }
        let shown: Vec<String> = crate::text::balance_quotes(ws).into_iter().map(|w| crate::text::show_quotes(w.w, &m.langs[k])).collect();
        Ok(Out {
            version: crate::version(),
            language: m.langs[k].code.clone(),
            frames,
            width: if frames == 0 { 0 } else { enc.len() / frames },
            enc,
            tokens: toks.iter().map(|t| t.id).collect(),
            token_frames: toks.iter().map(|t| t.frame).collect(),
            pieces: toks.iter().map(|t| m.pieces.get(t.id as usize).cloned().unwrap_or_default()).collect(),
            text: shown.join(" "),
        })
    }
}
