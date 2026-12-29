//! The dedicated translation models that are installed (a64: MADLAD-400): three fixed sentences, twice, in the own engine. There is no
//! recorded reference yet, so the step judges what it can on its own (some text, not cut, the same answer twice), compares two sentences
//! with the examples printed on the model card (where the card prints any), and writes the translations and a hash in the report, to be compared between machines.
//! a71: the installed Opus-MT models too, with the texts of their own list (`translate_opus`) and four beams, the setting of their cards.

use std::path::{Path, PathBuf};

use super::{clip, is_stop, machine, Ctx, STOPPED};
use crate::{
    catalog::{self, CatalogEntry},
    helpme::{golden, plan::DOWNLOAD_HARD_MAX_BYTES, report::Status},
    native::model::seq2seq::{engine::load_model, plant, run::Ev},
    translate_opus,
};

/// (target code, text, the translation the model card prints; "" = none).
pub type Text = (&'static str, &'static str, &'static str);

pub const TEXTS: [Text; 3] = [
    ("pt-BR", "I love pizza!", "Eu adoro pizza!"),
    ("de", "How are you, my friend?", "Wie geht es dir, mein Freund?"),
    ("en", "O gato dorme no sof\u{e1}. A chuva parou.", ""),
];

/// A model of this step, from either list.
pub struct Subject {
    pub name: &'static str,
    pub path: PathBuf,
    pub size: u64,
    pub texts: &'static [Text],
    pub beams: usize,
}

/// The installed models of this kind, the ones of the catalog first.
pub fn installed(models: &Path) -> Vec<Subject> {
    let mut v: Vec<Subject> = catalog::CATALOG
        .iter()
        .filter(|e| is_one(e) && e.size <= DOWNLOAD_HARD_MAX_BYTES && catalog::is_installed(models, e))
        .map(|e| Subject { name: e.name, path: models.join(e.file), size: e.size, texts: &TEXTS, beams: 1 })
        .collect();
    v.extend(opus(models));
    v
}

/// The installed Opus-MT models.
pub fn opus(models: &Path) -> Vec<Subject> {
    translate_opus::MODELS
        .iter()
        .filter_map(|m| {
            let path = m.path(models);
            let size = std::fs::metadata(&path).ok().filter(|x| x.is_file())?.len();
            Some(Subject { name: m.name, path, size, texts: m.samples, beams: translate_opus::BEAMS })
        })
        .collect()
}

/// A model that only translates: it cannot answer the chat checks of the battery.
pub fn is_one(e: &CatalogEntry) -> bool {
    e.translation && crate::translate::is_seq2seq_id(e.id)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub text: String,
    pub cut: bool,
}

/// `(status, name, detail)` of the checks. `first` and `second` are the answers to `texts` in two passes.
pub fn judge(texts: &[Text], first: &[Answer], second: &[Answer]) -> Vec<(Status, &'static str, String)> {
    if first.len() != texts.len() || first.iter().any(|a| a.text.trim().is_empty()) {
        return vec![(Status::Fail, "translation", "a translation came back empty".to_string())];
    }
    let cut = first.iter().filter(|a| a.cut).count();
    let mut out = vec![if cut == 0 { (Status::Pass, "translation", format!("{} texts translated", first.len())) } else { (Status::Finding, "translation", format!("{cut} of {} translations were cut (length limit or repetition)", first.len())) }];
    let same = plant(15) || first == second; // planted 15: two different answers go unnoticed
    out.push(if same { (Status::Pass, "repeat", "the same texts gave the same translations twice".to_string()) } else { (Status::Fail, "repeat", "the same texts gave two different translations".to_string()) });
    let bad: Vec<String> = texts.iter().zip(first).filter(|(t, a)| !t.2.is_empty() && a.text != t.2).map(|(t, a)| format!("\"{}\" instead of \"{}\"", a.text, t.2)).collect();
    if texts.iter().all(|t| t.2.is_empty()) {
        return out; // the card prints no translation
    }
    // the card shows the float model; this file is quantized, so a difference is something to read, not a failure
    out.push(if bad.is_empty() { (Status::Pass, "model card", "the examples of the model card came out as printed there".to_string()) } else { (Status::Finding, "model card", format!("different from the examples of the model card: {}", bad.join("; "))) });
    out
}

/// Free memory the step asks for (MB): the file and the working memory of one sentence; an estimate, not a measurement.
fn need_mb(size: u64) -> u64 {
    size / 1_048_576 + 800
}

pub async fn run(ctx: &Ctx, list: &[Subject]) {
    let j = &ctx.job;
    for e in list {
        if j.stopped() {
            return;
        }
        let g = Some(e.name);
        j.step("translate", &format!("Translation model {}: {} short texts, twice", e.name, e.texts.len()));
        let free = machine::basic(&ctx.st).ram_free_mb;
        if free < need_mb(e.size) {
            j.item("translate", Status::Skipped, "load", &format!("not enough free memory ({free} MB available, about {} MB needed)", need_mb(e.size)), g);
            j.model_state(e.name, "skipped", "");
            j.tick();
            continue;
        }
        j.model_state(e.name, "testing", "");
        let (path, texts, beams) = (e.path.clone(), e.texts, e.beams);
        let job = j.clone();
        let res = tokio::task::spawn_blocking(move || {
            let t0 = std::time::Instant::now();
            let model = load_model(&path)?;
            let load = t0.elapsed().as_secs_f32();
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            let pass = || -> Result<(Vec<Answer>, usize), String> {
                let (mut all, mut tokens) = (vec![], 0);
                for (code, text, _) in texts {
                    let mut out = String::new();
                    let r = pool.install(|| {
                        model.translate(code, text, beams, &mut |ev| {
                            if let Ev::Text(t) = ev {
                                out.push_str(t);
                            }
                            !job.stopped()
                        })
                    })?;
                    if r.stopped {
                        return Err(STOPPED.to_string());
                    }
                    tokens += r.out_tokens;
                    all.push(Answer { text: out, cut: r.cut });
                }
                Ok((all, tokens))
            };
            let t1 = std::time::Instant::now();
            let (first, tokens) = pass()?;
            let secs = t1.elapsed().as_secs_f32();
            Ok::<_, String>((first, pass()?.0, load, tokens, secs))
        })
        .await
        .unwrap_or_else(|_| Err("the translation model stopped unexpectedly".to_string()));
        match res {
            Err(err) if is_stop(&err) => j.model_state(e.name, "stopped", ""),
            Err(err) => {
                j.item("translate", Status::Fail, "load", &clip(&crate::errcode::english(&err), 240), g);
                j.model_state(e.name, "failed", "");
            }
            Ok((first, second, load, tokens, secs)) => {
                for (status, name, detail) in judge(texts, &first, &second) {
                    j.item("translate", status, name, &clip(&detail, 400), g);
                }
                let joined = first.iter().map(|a| a.text.as_str()).collect::<Vec<_>>().join("\n");
                for (t, a) in texts.iter().zip(&first) {
                    j.line("translate", &format!("{} [{}]: {} -> {}", e.name, t.0, t.1, clip(&a.text, 200)));
                }
                j.line("translate", &format!("{}: hash {} ({}-{}; no recorded reference); loaded in {load:.1} s, {tokens} tokens in {secs:.1} s (one short run)", e.name, golden::key_of(joined.as_bytes()), std::env::consts::OS, std::env::consts::ARCH));
                j.model_state(e.name, "done", "");
            }
        }
        j.tick();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answers(texts: [&str; 3]) -> Vec<Answer> {
        texts.iter().map(|t| Answer { text: t.to_string(), cut: false }).collect()
    }

    #[test]
    fn a64_mt_the_battery_judges_the_translations() {
        let good = answers([TEXTS[0].2, TEXTS[1].2, "The cat sleeps on the sofa. The rain stopped."]);
        let states = |a: &[Answer], b: &[Answer]| judge(&TEXTS, a, b).iter().map(|x| (x.0, x.1)).collect::<Vec<_>>();
        assert_eq!(states(&good, &good), [(Status::Pass, "translation"), (Status::Pass, "repeat"), (Status::Pass, "model card")]);
        let other = answers(["Eu amo pizza!", TEXTS[1].2, "x"]);
        assert_eq!(states(&other, &other)[2], (Status::Finding, "model card"));
        assert_eq!(states(&good, &other)[1], (Status::Fail, "repeat"));
        assert_eq!(states(&answers(["", "a", "b"]), &good), [(Status::Fail, "translation")]);
        let mut cut = good.clone();
        cut[2].cut = true;
        assert_eq!(states(&cut, &cut)[0], (Status::Finding, "translation"));
        // a71: a card without a printed translation gives no check of its own
        let two = translate_opus::find("opus-mt-tiny-en-es").unwrap().samples;
        assert_eq!(judge(two, &good[..2], &good[..2]).iter().map(|x| x.1).collect::<Vec<_>>(), ["translation", "repeat"]);
    }

    #[test]
    fn a64_mt_the_battery_offers_the_model_and_never_chats_with_it() {
        let e = catalog::find("madlad400-3b-mt").unwrap();
        assert!(is_one(e) && !is_one(catalog::find("translategemma-4b").unwrap()));
        assert!(crate::helpme::plan::battery_candidate(e, 8192), "offered for download");
        let dir = std::env::temp_dir().join(format!("buriti-mt-battery-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(installed(&dir).is_empty());
        std::fs::write(dir.join(e.file), b"x").unwrap();
        assert_eq!(installed(&dir).iter().map(|x| x.name).collect::<Vec<_>>(), [e.name]);
        // a71: an installed Opus-MT model is tested too, a folder without its converted file is not
        let m = &translate_opus::MODELS[0];
        std::fs::create_dir_all(dir.join("translate").join(translate_opus::MODELS[1].id)).unwrap();
        std::fs::create_dir_all(m.path(&dir).parent().unwrap()).unwrap();
        std::fs::write(m.path(&dir), b"x").unwrap();
        assert_eq!(installed(&dir).iter().map(|x| (x.name, x.beams)).collect::<Vec<_>>(), [(e.name, 1), (m.name, 4)]);
        assert!(!crate::helpme::steps::embed::installed(&dir).iter().any(|x| x.id == e.id), "not an embedding model");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
