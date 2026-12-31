//! Step "speech": the installed voices speak one sentence, and the installed Whisper models write down what was said. The two check each other: the words
//! that come back are compared with the sentence. Without a voice, macOS lends its own (`/usr/bin/say`). How a voice SOUNDS is a question for the
//! person (`eyes.rs`). Nothing is downloaded.

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use super::{clip, is_stop, machine, memory::plant, Ctx, STOPPED};
use crate::{
    audiogen::types::{Audio, SpeakRequest},
    audiogen_catalog::{self, AudEntry},
    helpme::report::Status,
    whisper::models::{WhisperModel, MODELS},
};

/// (language of the catalog, code for Whisper, sentence)
const SAY: [(&str, &str, &str); 22] = [
    ("en-US", "en", "The small boat crossed the quiet river early in the morning."),
    ("en", "en", "The small boat crossed the quiet river early in the morning."),
    ("pt-BR", "pt", "O pequeno barco atravessou o rio calmo de manh\u{e3} cedo."),
    // written by AI, never read by a native speaker
    ("es-ES", "es", "El barco pequeño cruzó el río tranquilo temprano por la mañana."),
    ("fr", "fr", "Le petit bateau a traversé la rivière calme tôt le matin."),
    ("de", "de", "Das kleine Boot fuhr früh am Morgen über den ruhigen Fluss."),
    ("it", "it", "La piccola barca ha attraversato il fiume tranquillo la mattina presto."),
    ("nl", "nl", "De kleine boot stak vroeg in de ochtend de rustige rivier over."),
    ("ru", "ru", "Маленькая лодка пересекла тихую реку рано утром."),
    ("tr", "tr", "Küçük tekne sabah erkenden sakin nehri geçti."),
    ("hi", "hi", "छोटी नाव ने सुबह जल्दी शांत नदी पार की।"),
    ("ja", "ja", "小さな船が朝早く静かな川を渡りました。"),
    ("zh", "zh", "清晨，一条小船驶过平静的河面。"),
    ("ko", "ko", "작은 배가 아침 일찍 조용한 강을 건넜습니다."),
    ("sv", "sv", "Den lilla båten korsade den lugna floden tidigt på morgonen."),
    ("da", "da", "Den lille båd krydsede den stille flod tidligt om morgenen."),
    ("fi", "fi", "Pieni vene ylitti rauhallisen joen varhain aamulla."),
    ("sw", "sw", "Mashua ndogo ilivuka mto mtulivu asubuhi na mapema."),
    // a74, the single-language VITS voices: written by AI, never read by a native speaker. Igbo has no row: Whisper has no Igbo, nothing could check it
    ("ha", "ha", "Ƙaramin jirgin ruwa ya ƙetare kogin da sassafe."),
    ("yo", "yo", "Ọkọ̀ ojú omi kékeré náà kọjá odò ní kùtùkùtù òwúrọ̀."),
    ("km", "km", "ទូកតូចបានឆ្លងទន្លេដ៏ស្ងប់ស្ងាត់នៅពេលព្រឹកព្រលឹម។"),
    ("bn", "bn", "ছোট নৌকাটি ভোরবেলা শান্ত নদী পার হলো।"),
];

pub fn voices(models: &Path) -> Vec<&'static AudEntry> {
    audiogen_catalog::all().into_iter().filter(|e| e.available && !e.voices.is_empty() && audiogen_catalog::is_installed(models, e)).collect()
}

/// The smallest voice that speaks the language of the page and that this step can test, else the smallest English one.
pub fn voice_to_add(page_lang: &str) -> Option<&'static AudEntry> {
    let smallest = |lang: &str| audiogen_catalog::all().into_iter().filter(|e| e.available && !e.voices.is_empty() && !e.files.is_empty() && audiogen_catalog::speaks(e, lang)).min_by_key(|e| e.total_size());
    let lang = audiogen_catalog::canonical_lang(page_lang).unwrap_or_default();
    SAY.iter().find(|(l, _, _)| *l == lang).and_then(|(l, _, _)| smallest(l)).or_else(|| smallest("en-US"))
}

pub fn whispers(dir: &Path) -> Vec<&'static WhisperModel> {
    MODELS.iter().filter(|m| dir.join(m.file).is_file()).collect()
}

fn words(s: &str) -> Vec<String> {
    // Japanese and Chinese have no spaces between words: each character counts as one
    if s.chars().any(|c| matches!(c, '\u{3040}'..='\u{30ff}' | '\u{4e00}'..='\u{9fff}')) {
        return s.chars().filter(|c| c.is_alphanumeric()).map(String::from).collect();
    }
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// The share of the words of `said` that came back, in order (0 to 1).
pub fn heard(said: &str, got: &str) -> f64 {
    let (a, b) = (words(said), words(got));
    if a.is_empty() {
        return 0.0;
    }
    if plant(3) {
        return 1.0;
    }
    // longest common subsequence
    let mut row = vec![0usize; b.len() + 1];
    for x in &a {
        let mut diag = 0;
        for (k, y) in b.iter().enumerate() {
            let up = row[k + 1];
            row[k + 1] = if x == y { diag + 1 } else { up.max(row[k]) };
            diag = up;
        }
    }
    row[b.len()] as f64 / a.len() as f64
}

/// Is there a sound of a plausible length for one sentence? The reason when not.
pub fn sounds(a: &Audio) -> Result<f64, String> {
    let secs = a.samples.len() as f64 / a.sample_rate.max(1) as f64;
    let rms = (a.samples.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / a.samples.len().max(1) as f64).sqrt();
    if a.samples.iter().any(|x| !x.is_finite()) {
        return Err("the sound has values that are not numbers".into());
    }
    if rms < 0.003 && !plant(4) {
        return Err(format!("the sound is silence ({secs:.1} s, level {rms:.4})"));
    }
    if !(1.0..=20.0).contains(&secs) {
        return Err(format!("{secs:.1} s is not a plausible length for this sentence"));
    }
    Ok(secs)
}

/// 16 kHz mono 16-bit WAV, what Whisper takes.
pub fn wav16(samples: &[i16]) -> Vec<u8> {
    let n = samples.len() as u32 * 2;
    let mut w = Vec::with_capacity(44 + n as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + n).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&16_000u32.to_le_bytes());
    w.extend_from_slice(&32_000u32.to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&n.to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

/// What Whisper will hear: the sentence, its language and the sound.
struct Spoken {
    text: &'static str,
    lang: &'static str,
    by: String,
    wav: Vec<u8>,
}

pub async fn run(ctx: &Ctx) {
    let j = &ctx.job;
    let v = voices(&ctx.st.paths.models);
    let w = whispers(&ctx.st.paths.whisper_models_dir());
    j.step("speech", "Speech: spoken audio and transcription");
    j.touch("speech");
    ctx.stop_engine().await;
    let mut spoken: Vec<Spoken> = vec![];
    if v.is_empty() {
        j.item("speech", Status::Skipped, "spoken audio", "no voice model is installed", None);
    }
    for e in v {
        if j.stopped() {
            return;
        }
        match speak(ctx, e).await {
            Ok(Some(s)) => spoken.push(s),
            Ok(None) => {}
            Err(_) => return,
        }
    }
    if w.is_empty() {
        j.item("speech", Status::Skipped, "transcription", "no Whisper model is installed", None);
        return;
    }
    if spoken.is_empty() {
        match system_voice(ctx).await {
            Some(s) => spoken.push(s),
            None => {
                j.item("speech", Status::Skipped, "transcription", "there is no spoken sentence to transcribe: install a voice model (tab Models, Audio) and run again", None);
                return;
            }
        }
    }
    // every Whisper hears the first voice, and the largest one hears them all: that is the only check of WHAT the other voices say
    let sizes: Vec<u64> = w.iter().map(|m| m.size).collect();
    for (m, voices) in w.into_iter().zip(hears(&sizes, spoken.len())) {
        for s in &spoken[..voices] {
            if j.stopped() {
                return;
            }
            transcribe(ctx, m, s).await;
        }
    }
    ctx.st.whisper.stop().await;
}

/// One sentence with the first voice. `Err` = stopped.
async fn speak(ctx: &Ctx, e: &'static AudEntry) -> Result<Option<Spoken>, String> {
    let j = &ctx.job;
    let g = Some(e.name);
    let Some(&(lang, code, text)) = SAY.iter().find(|(l, _, _)| audiogen_catalog::speaks(e, l)) else {
        j.item("speech", Status::Skipped, "spoken audio", "the step has no sentence in a language of this model", g);
        return Ok(None);
    };
    let free = machine::basic(&ctx.st).ram_free_mb;
    if free < e.min_ram_mb {
        j.item("speech", Status::Skipped, "spoken audio", &format!("only {free} MB of memory are free and about {} MB are needed", e.min_ram_mb), g);
        return Ok(None);
    }
    let Some(engine) = crate::audiogen_api::speaker_for(ctx.st.port) else { return Ok(None) };
    let dir = audiogen_catalog::folder_of(&ctx.st.paths.models, e.id);
    let req = SpeakRequest { text: text.to_string(), voice: e.voices[0].id.to_string(), speed: 1.0, lang: lang.to_string() };
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    let t0 = Instant::now();
    let mut h = tokio::task::spawn_blocking(move || engine.speak(&dir, &req, &c2, &|_, _| {}));
    let res = match j.or_stop(&mut h).await {
        Some(r) => r,
        None => {
            cancel.store(true, Ordering::SeqCst);
            let _ = h.await; // one heavy thing at a time: it really ends first
            return Err(STOPPED.to_string());
        }
    };
    let took = t0.elapsed().as_secs_f64();
    match res.unwrap_or_else(|_| Err("the voice engine stopped unexpectedly".to_string())) {
        Err(why) => {
            j.item("speech", Status::Fail, "spoken audio", &clip(&crate::errcode::english(&why), 240), g);
            Ok(None)
        }
        Ok(a) => match sounds(&a) {
            Err(why) => {
                j.item("speech", Status::Finding, "spoken audio", &why, g);
                Ok(None)
            }
            Ok(secs) => {
                j.item("speech", Status::Pass, "spoken audio", &format!("{secs:.1} s of sound in {took:.1} s (load included), language {lang}; how it sounds is a question for the person"), g);
                let x = crate::wavconv::resample(&a.samples, a.sample_rate, 16_000);
                let pcm: Vec<i16> = x.iter().map(|&v| (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16).collect();
                Ok(Some(Spoken { text, lang: code, by: e.name.to_string(), wav: wav16(&pcm) }))
            }
        },
    }
}

/// macOS: the voice of the system, when no voice model is there.
async fn system_voice(ctx: &Ctx) -> Option<Spoken> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let (_, lang, text) = SAY[0];
    std::fs::create_dir_all(&ctx.tmp).ok()?;
    let file = ctx.tmp.join("say.wav");
    let mut cmd = tokio::process::Command::new("/usr/bin/say");
    cmd.arg("-o").arg(&file).args(["--file-format=WAVE", "--data-format=LEI16@16000", text]).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).kill_on_drop(true);
    let out = ctx.job.or_stop(tokio::time::timeout(std::time::Duration::from_secs(60), cmd.status())).await?;
    if !out.ok()?.ok()?.success() {
        return None;
    }
    let pcm = crate::wavconv::to_16k_mono(&std::fs::read(&file).ok()?).ok()?;
    Some(Spoken { text, lang, by: "the voice of macOS (it speaks the language of the system: an English sentence can be hard to read for it)".to_string(), wav: wav16(&pcm) })
}

/// How many of the spoken voices each Whisper hears.
fn hears(sizes: &[u64], voices: usize) -> Vec<usize> {
    let top = sizes.iter().copied().max();
    sizes.iter().map(|&s| if Some(s) == top && !plant(9) { voices } else { voices.min(1) }).collect()
}

async fn transcribe(ctx: &Ctx, m: &'static WhisperModel, s: &Spoken) {
    let j = &ctx.job;
    let g = Some(m.file);
    j.step("speech", &format!("Transcription with {}", m.file));
    let mut set = ctx.st.settings.read().await.clone();
    set.whisper_model = m.id.to_string();
    set.whisper_engine = "native".to_string();
    for (vad, name) in [(false, "transcription"), (true, "transcription, silence skipped")] {
        let job = crate::whisper::Job { wav: s.wav.clone(), language: Some(s.lang.to_string()), vad, ..Default::default() };
        let t0 = Instant::now();
        match j.or_stop(ctx.st.whisper.transcribe(&set, job)).await {
            None => return,
            Some(Ok(t)) => {
                let share = heard(s.text, &t.text);
                let st = if share >= 0.6 { Status::Pass } else { Status::Finding };
                j.item("speech", st, name, &format!("{:.0}% of the words of the sentence came back in {:.1} s{}; spoken by {}; heard: \"{}\"", share * 100.0, t0.elapsed().as_secs_f64(), if vad { "" } else { " (load included)" }, s.by, clip(&t.text, 160)), g);
            }
            Some(Err(e)) if is_stop(&e) => return,
            Some(Err(e)) => j.item("speech", if vad { Status::Skipped } else { Status::Fail }, name, &clip(&crate::errcode::english(&e), 240), g),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails with plant 3.
    #[test]
    fn the_words_that_come_back_are_counted_in_order() {
        let t = SAY[0].2;
        assert_eq!(heard(t, "the small boat crossed the quiet river, early in the morning"), 1.0);
        assert!(heard(t, "The small boat crossed a quiet river early this morning") >= 0.6);
        assert!(heard(t, "Thank you for watching") < 0.2);
        assert_eq!(heard(t, ""), 0.0);
    }

    /// Fails with plant 9.
    #[test]
    fn the_largest_whisper_hears_every_voice() {
        assert_eq!(hears(&[10, 30, 20], 4), [1, 4, 1]);
        assert_eq!(hears(&[10], 1), [1]);
        assert_eq!(hears(&[10, 20], 0), [0, 0]);
    }

    /// Fails with plant 4.
    #[test]
    fn the_voice_added_speaks_the_language_of_the_page_or_english() {
        for (page, lang) in [("pt", "pt-BR"), ("es", "es-ES"), ("ja", "ja"), ("en", "en-US"), ("zu", "en-US"), ("", "en-US")] {
            assert!(audiogen_catalog::speaks(voice_to_add(page).unwrap(), lang), "{page}");
        }
        assert!(heard("小さな船", "小さい船") >= 0.6);
    }

    #[test]
    fn silence_and_an_implausible_length_are_told_from_speech() {
        let a = |secs: f32, level: f32| Audio { samples: (0..(secs * 16_000.0) as usize).map(|i| level * (i as f32 * 0.2).sin()).collect(), sample_rate: 16_000 };
        assert!(sounds(&a(3.0, 0.2)).is_ok());
        assert!(sounds(&a(3.0, 0.0)).is_err());
        assert!(sounds(&a(0.2, 0.2)).is_err() && sounds(&a(60.0, 0.2)).is_err());
        assert!(sounds(&Audio { samples: vec![], sample_rate: 16_000 }).is_err());
    }

    #[test]
    fn the_wav_is_the_one_the_transcriber_reads() {
        let w = wav16(&vec![100i16; 16_000]);
        assert_eq!(crate::wavconv::to_16k_mono(&w).unwrap().len(), 16_000);
    }
}
