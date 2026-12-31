//! Opus-MT in the Translate window (ROADMAP item 94, round a71): small translation models of the University of Helsinki for computers with
//! little memory. EXPERIMENTAL: no real file was run yet. The model itself is `native::model::seq2seq::marian`.
//!
//! What this file has: the list of the models offered (address, size and SHA-256 of every file, pinned to one revision of the official
//! repository; licence; credit), the languages of each one, the download, and what happens after it: the folder is converted at once into
//! ONE file (`marian_convert`) and the originals are deleted, so a model of 890 MB ends as about 240 MB on disk.
//!
//! Only repositories whose OFFICIAL copy has a `model.safetensors` are listed: nothing here opens a `pytorch_model.bin` (a Python pickle).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use serde_json::{json, Value};

use crate::{
    download::{FolderCheck, PartSpec},
    engine::ChatMsg,
    errcode::coded,
    native::model::seq2seq::{engine::role, marian_convert, opus_plant},
    server::Shared,
    translate::{TrModel, MAX_CHARS},
};

/// `models/<ROOT>/<id>/model.gguf`: folders of their own, so that the list of chat models never sees them.
const ROOT: &str = "translate";
pub const FILE: &str = "model.gguf";
/// `num_beams` of the `generation_config.json` of the large models.
pub const BEAMS: usize = 4;
pub const LICENSE: &str = "Apache 2.0";
pub const LICENSE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";
/// The publication the cards ask to cite.
pub const CREDIT_URL: &str = "https://doi.org/10.1007/s10579-023-09704-w";

pub struct OpusModel {
    /// folder name and id of the request
    pub id: &'static str,
    pub name: &'static str,
    pub repo: &'static str,
    pub rev: &'static str,
    /// (name, size, SHA-256): the hash of the weights and of the tokenizer is the one the Hub states; those of the two JSON files (which the Hub
    /// lists by git hash) were computed from the bytes of this revision after their git hash was checked
    pub files: [(&'static str, u64, &'static str); 4],
    /// about how much the converted file takes
    pub disk: u64,
    /// codes of the window the model reads
    pub from: &'static [&'static str],
    /// code of the window -> language token (`""`: one target language, no token)
    pub to: &'static [(&'static str, &'static str)],
    /// two texts for the battery: (target, text, the translation the model card prints or "")
    pub samples: &'static [(&'static str, &'static str, &'static str)],
    /// this model was also released under CC-BY 4.0
    pub cc_by: bool,
}

const EN: [&str; 2] = ["en", "en-GB"];

/// Smallest first. BLEU numbers in the texts of the page come from the model cards (FLORES).
pub static MODELS: [OpusModel; 5] = [
    OpusModel {
        id: "opus-mt-tiny-en-es",
        name: "Opus-MT tiny (English to Spanish)",
        repo: "Helsinki-NLP/opus-mt_tiny_eng-spa",
        rev: "691fd47381a57d0de256a0e0b201bd83d1f48ba0",
        files: [
            ("model.safetensors", 50_743_442, "07ab3dac293f778976a09d0fbd990b2b35bee927b559c5777ab7c1f293912996"),
            ("source.spm", 819_637, "a8aac80a036107c9c0b1e670f24045d869e39cec21c15936c4670d30676810d6"),
            ("vocab.json", 788_996, "27a12c7bbfa3bef11ad10285e4b991f666f7af4cea35bb95b3268a86e06b15e2"),
            ("config.json", 957, "480c811721f0a0dca0aa632ceb566570f06c46d15ad9bbdfcbec58af4734aef0"),
        ],
        disk: 20_000_000,
        from: &EN,
        to: &[("es", ""), ("es-MX", "")],
        samples: &[("es", "The area is also home to species of animals and birds with a wide variety.", ""), ("es", "The meeting starts at 9:30 tomorrow.", "")],
        cc_by: false,
    },
    OpusModel {
        id: "opus-mt-tiny-es-en",
        name: "Opus-MT tiny (Spanish to English)",
        repo: "Helsinki-NLP/opus-mt_tiny_spa-eng",
        rev: "ca15fbd0a8412a473b95e010ad54429a7a34a7ba",
        files: [
            ("model.safetensors", 50_743_442, "e062f88efd37294db6b11e2ced39dd5e529970644040d12d3d395a231d479563"),
            ("source.spm", 819_359, "a40ad94d67f431248d5dec9c7f0ded19efce671568ff07c959ee58ca50590265"),
            ("vocab.json", 788_609, "a2efd26a550481379f0aafbf2b6252914fd20e537457a258f830d05dd7a8e2c2"),
            ("config.json", 957, "480c811721f0a0dca0aa632ceb566570f06c46d15ad9bbdfcbec58af4734aef0"),
        ],
        disk: 20_000_000,
        from: &["es", "es-MX"],
        to: &[("en", ""), ("en-GB", "")],
        samples: &[("en", "La reuni\u{f3}n empieza ma\u{f1}ana a las 9:30.", ""), ("en", "El gato duerme en el sof\u{e1}.", "")],
        cc_by: false,
    },
    OpusModel {
        id: "opus-mt-en-pt",
        name: "Opus-MT big (English to Portuguese)",
        repo: "Helsinki-NLP/opus-mt-tc-big-en-pt",
        rev: "7dbc47b4bbb32df36f110f63a9d71376100fa58e",
        files: [
            ("model.safetensors", 465_035_080, "f1772ec97f6cb5b942bb6a5555a04272960a228a523f7ed47e24014236aa1716"),
            ("source.spm", 802_741, "7a7fcf812cf03a5785daa35d4932bbbe69e7e605c0fe56fce5a3f731d6c355aa"),
            ("vocab.json", 1_380_764, "dad10ad0acbf34ad92af16cb37fd71732d2b73851274698d58c5439386b506a1"),
            ("config.json", 1_076, "ca76b1818f066007e94fb2519c0752320cee36a5d4947bf7ef4477c845feacc5"),
        ],
        disk: 250_000_000,
        from: &EN,
        // the only model of the list that tells the two kinds of Portuguese apart
        to: &[("pt-BR", ">>pob<<"), ("pt-PT", ">>por<<")],
        samples: &[("pt-PT", "Tom tried to stab me.", "O Tom tentou esfaquear-me."), ("pt-PT", "He has been to Hawaii several times.", "Ele j\u{e1} esteve no Hava\u{ed} v\u{e1}rias vezes."), ("pt-BR", "The bus was late, so I walked home.", "")],
        cc_by: true,
    },
    OpusModel {
        id: "opus-mt-romance-to",
        name: "Opus-MT big (Romance languages to English, German, French, Portuguese and Spanish)",
        repo: "Helsinki-NLP/opus-mt-tc-bible-big-itc-deu_eng_fra_por_spa",
        rev: "1e2d7fdb3efe97f060c21c57069cda1ef3f6f376",
        files: [
            ("model.safetensors", 891_357_220, "da04ff3a6f81336247162a8181522179b6f0449f88dbb6718b4121bce52565dc"),
            ("source.spm", 804_986, "0de5d95ad9b90d3e6df60681716862521db8f36b0c6afa158dee6592eef0e1ad"),
            ("vocab.json", 1_116_176, "756e8ef0401b5e160550849ed96fb2c0ea30b7393edd7671e521451fdb07e85e"),
            ("config.json", 1_104, "c52a2711fb24d067349e0ad82d40c1c87eadd2b661bb361710044330f2f3770a"),
        ],
        disk: 240_000_000,
        from: &["pt-BR", "pt-PT", "es", "es-MX", "fr", "fr-CA", "it", "ro", "ht", "pap"],
        to: &[("en", ">>eng<<"), ("en-GB", ">>eng<<"), ("de", ">>deu<<"), ("fr", ">>fra<<"), ("fr-CA", ">>fra<<"), ("pt-BR", ">>por<<"), ("pt-PT", ">>por<<"), ("es", ">>spa<<"), ("es-MX", ">>spa<<")],
        samples: &[("en", "O gato dorme no sof\u{e1}. A chuva parou.", ""), ("es", "A reuni\u{e3}o come\u{e7}a amanh\u{e3} \u{e0}s 9h30.", "")],
        cc_by: false,
    },
    OpusModel {
        id: "opus-mt-to-romance",
        name: "Opus-MT big (English, German, French, Portuguese and Spanish to Romance languages)",
        repo: "Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-itc",
        rev: "b71507749c671fb6ddd99b66ebb7d5ca5d17225f",
        files: [
            ("model.safetensors", 891_795_920, "aacd099df16848b218c2db3558d3ce201d4471fa6b29fa50dfa08767ae86a53a"),
            ("source.spm", 806_917, "54be9a51c39e97d551ad21e4c7fd753ef18176f36e7a4546092cc038229a86de"),
            ("vocab.json", 1_118_147, "8727c50665ce323f8e3e48e489f199b7e39b867e52eaac19883cb7b4ef18fb8a"),
            ("config.json", 1_104, "59fa69abfb2b3992dd7b136abcc50eb0aca2327fe341d132e4d865c0a098dbd2"),
        ],
        disk: 240_000_000,
        from: &["en", "en-GB", "de", "es", "es-MX", "fr", "fr-CA", "pt-BR", "pt-PT"],
        to: &[
            ("pt-BR", ">>por<<"), ("pt-PT", ">>por<<"), ("es", ">>spa<<"), ("es-MX", ">>spa<<"), ("fr", ">>fra<<"), ("fr-CA", ">>fra<<"), ("it", ">>ita<<"),
            ("ro", ">>ron<<"), ("ht", ">>hat<<"), ("pap", ">>pap<<"),
        ],
        samples: &[("pt-BR", "The bus was late, so I walked home.", ""), ("fr", "O gato dorme no sof\u{e1}.", "")],
        cc_by: false,
    },
];

impl OpusModel {
    pub fn job(&self) -> String {
        format!("translate:{}", self.id)
    }
    /// The path below the models folder.
    pub fn file(&self) -> String {
        format!("{ROOT}/{}/{FILE}", self.id)
    }
    pub fn path(&self, models: &Path) -> PathBuf {
        models.join(ROOT).join(self.id).join(FILE)
    }
    pub fn download_size(&self) -> u64 {
        self.files.iter().map(|f| f.1).sum()
    }
    fn page(&self) -> String {
        format!("https://huggingface.co/{}", self.repo)
    }
    fn credit(&self) -> &'static str {
        "Language Technology Research Group, University of Helsinki (Helsinki-NLP), OPUS-MT"
    }
    fn license(&self) -> &'static str {
        if self.cc_by {
            "Apache 2.0 (or CC-BY 4.0)"
        } else {
            LICENSE
        }
    }
}

pub fn find(id: &str) -> Option<&'static OpusModel> {
    MODELS.iter().find(|m| m.id == id)
}

/// The entries of the window, in the order of `MODELS`.
pub fn list(models: &Path) -> Vec<TrModel> {
    MODELS
        .iter()
        .map(|m| {
            let len = std::fs::metadata(m.path(models)).ok().filter(|x| x.is_file()).map(|x| x.len());
            TrModel {
                id: m.id.to_string(),
                name: m.name.to_string(),
                file: m.file(),
                size: len.unwrap_or(m.download_size()),
                installed: len.is_some(),
                desc: String::new(),
                key: m.id.to_string(),
                seq2seq: true,
                hymt: false,
                afri: false,
                opus: Some(m),
            }
        })
        .collect()
}

/// What the page shows about a model of this file.
pub fn info(m: &OpusModel) -> Value {
    json!({
        "license": m.license(), "license_url": LICENSE_URL, "credit": m.credit(), "credit_url": CREDIT_URL, "page": m.page(),
        "download": m.download_size(), "disk": m.disk, "job": m.job(), "experimental": true,
    })
}

/// The languages with their regional forms count as one, except where the model has a token for each (it then has other sources only).
fn same(a: &str, b: &str) -> bool {
    a.split('-').next() == b.split('-').next()
}

/// The message for the engine. The source language is checked but never told to the model (it has no place for it).
pub fn message(m: &OpusModel, source: &str, target: &str, text: &str, beams: usize) -> Result<ChatMsg, String> {
    if text.trim().is_empty() || text.chars().count() > MAX_CHARS || same(source, target) {
        return Err(coded("err_tr_bad_request", &[], "The translation request is invalid (a model, a target language and a text are required; the text has at most 20,000 characters)."));
    }
    let no = |code: &str| Err(coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'.")));
    if !m.to.iter().any(|t| t.0 == target) {
        return no(target);
    }
    // planted 15: a text in a language the model does not read is accepted
    if source != "auto" && !m.from.contains(&source) && !opus_plant(15) {
        return no(source);
    }
    Ok(ChatMsg { role: role(target, beams), content: text.trim().to_string() })
}

/// The folder of a finished download -> `model.gguf`; the downloaded files are deleted. Runs before the folder gets its final name, and an
/// error deletes the download (the files were checked by their hash, so a second try would end the same way).
pub fn prepare(dir: &Path, m: &OpusModel) -> Result<(), String> {
    let fail = |why: String| coded("err_opus_convert", &[&why], format!("The translation model was downloaded but could not be prepared: {why}"));
    let page = m.page();
    marian_convert::convert(dir, &dir.join(FILE), &marian_convert::Info { name: m.name, license: m.license(), source: &page, targets: m.to }).map_err(fail)?;
    if opus_plant(16) {
        return Ok(()); // planted 16: the original files stay on the disk
    }
    for f in &m.files {
        std::fs::remove_file(dir.join(f.0)).map_err(|e| fail(e.to_string()))?;
    }
    Ok(())
}

fn specs(m: &OpusModel, base: Option<&str>) -> Vec<PartSpec> {
    let origin = base.unwrap_or(crate::hf::PUBLIC_BASE).trim_end_matches('/');
    m.files.iter().map(|&(name, size, sha)| PartSpec { url: format!("{origin}/{}/resolve/{}/{name}", m.repo, m.rev), name: name.to_string(), size, sha256: sha.to_string() }).collect()
}

type ApiErr = (StatusCode, String);

#[derive(serde::Deserialize)]
struct IdBody {
    id: String,
}

fn of(b: &IdBody) -> Result<&'static OpusModel, ApiErr> {
    find(&b.id).ok_or_else(|| (StatusCode::NOT_FOUND, coded("err_dl_plan", &[], "The list of files to download is not valid.")))
}

async fn download_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let m = of(&b)?;
    let dir = st.paths.models.join(ROOT).join(m.id);
    if dir.exists() && !m.path(&st.paths.models).is_file() {
        let _ = std::fs::remove_dir_all(&dir); // a folder without the converted file is not an installed model
    }
    let base = crate::hf::test_origin().map(|u| u.origin().ascii_serialization());
    let check: FolderCheck = Arc::new(move |dir: &Path| prepare(dir, m));
    st.downloads.start_folder_root("translate", ROOT, st.paths.clone(), m.job(), m.id.to_string(), specs(m, base.as_deref()), Some(check)).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({ "job": m.job() })))
}

async fn delete_route(State(st): State<Shared>, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    let m = of(&b)?;
    if st.downloads.list().iter().any(|p| p.id == m.job() && p.state == "running") {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    // an open file cannot be deleted on Windows: the engine lets it go first
    crate::translate::release(&st, &m.path(&st.paths.models)).await?;
    let root = st.paths.models.join(ROOT);
    let mut existed = false;
    for p in [root.join(m.id), root.join(format!("{}.partdir", m.id))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            existed = true;
            std::fs::remove_dir_all(&p).map_err(|e| (StatusCode::BAD_REQUEST, coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))))?;
        }
    }
    Ok(Json(json!({ "removed": existed })))
}

/// Mounted under `/api`; the owner of the computer only (`lan::ROUTE_CLASSES`).
pub fn routes() -> Router<Shared> {
    Router::new().route("/translate/opus/download", post(download_route)).route("/translate/opus/delete", post(delete_route))
}

#[cfg(test)]
#[path = "translate_opus_tests.rs"]
mod tests;
