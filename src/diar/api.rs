//! The routes of the speaker models and the diarized answer of the transcription route.
//!
//! * `GET  /api/diar/model`     the two files (sizes, licences, credits), installed, installing, working
//! * `POST /api/diar/download`  starts the download (job `diar`)
//! * `POST /api/diar/delete`    removes the files (refused while they work or download)
//!
//! Network class (`lan.rs`): `/api/diar` is an owner-only row. The answer itself comes from `POST /v1/audio/transcriptions` with
//! `response_format=diarized_json`, in the shape of the OpenAI API (`TranscriptionDiarized` of its Python library): `task`, `duration`, `text`, `usage` and
//! `segments` with `type`, `id`, `start`, `end`, `text` and `speaker` (`A`, `B`, ... by who talks first; `unknown` when no voice was found).

use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::{
    errcode::{coded, coded_owned},
    openai::oai_err,
    server::Shared,
};

use super::{
    catalog,
    join::{self, Line, Piece},
    nets::{EmbNet, OnnxEmb, OnnxSeg, SegNet},
    plant, Options, MAX_SPEAKERS,
};

type ApiErr = (StatusCode, String);
pub(crate) type Nets = (Box<dyn SegNet + Send>, Box<dyn EmbNet + Send>);
pub(crate) type Loader = Arc<dyn Fn(&Path) -> Result<Nets, String> + Send + Sync>;

pub fn routes() -> Router<Shared> {
    Router::new().route("/diar/model", get(model_route)).route("/diar/download", post(download_route)).route("/diar/delete", post(delete_route))
}

/// One recording at a time: the work takes every core.
static TURN: Semaphore = Semaphore::const_new(1);
/// Requests that use the files now or are about to.
static WORKING: AtomicUsize = AtomicUsize::new(0);

struct Working;

impl Working {
    fn new() -> Working {
        WORKING.fetch_add(1, Ordering::SeqCst);
        Working
    }
}

impl Drop for Working {
    fn drop(&mut self) {
        WORKING.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
pub(crate) static LOADERS: std::sync::Mutex<Vec<(u16, Loader)>> = std::sync::Mutex::new(Vec::new());

fn loader(port: u16) -> Loader {
    #[cfg(test)]
    if let Some((_, l)) = LOADERS.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return l.clone();
    }
    let _ = port;
    Arc::new(|dir: &Path| {
        let seg = OnnxSeg::load(&dir.join(catalog::FILES[0].file))?;
        let emb = OnnxEmb::load(&dir.join(catalog::FILES[1].file))?;
        Ok((Box::new(seg) as Box<dyn SegNet + Send>, Box::new(emb) as Box<dyn EmbNet + Send>))
    })
}

// ------------------------------------------------------------------------------------------------ the diarized answer

/// A recording that waits for its transcript: the audio is kept and the files are known to be there.
pub(crate) struct Voices {
    samples: Vec<i16>,
    speakers: Option<usize>,
    dir: std::path::PathBuf,
    loader: Loader,
    _working: Working,
}

/// Before the transcription: refuses at once when the speaker models are not installed.
pub(crate) fn prepare(st: &Shared, samples: &[i16], speakers: Option<usize>) -> Result<Voices, Response> {
    let working = Working::new(); // before the look at the files, so that a delete cannot come in between
    if !catalog::installed(&st.paths.models) && !plant(16) {
        return Err(oai_err(StatusCode::CONFLICT, "speaker_model_not_ready", "`diarized_json` needs the speaker models: download them on the Create audio screen (\"Who spoke\")."));
    }
    Ok(Voices { samples: samples.to_vec(), speakers, dir: catalog::folder(&st.paths.models), loader: loader(st.port), _working: working })
}

impl Voices {
    /// After the transcription: who spoke, joined to the text.
    pub(crate) async fn answer(self, segments: Vec<Piece>, words: Vec<Piece>, text: String, duration: f64) -> Response {
        let Ok(_turn) = TURN.acquire().await else {
            return oai_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "The speaker models are not available.");
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let _stop = crate::whisper::native::CancelOnDrop(cancel.clone());
        let done = tokio::task::spawn_blocking(move || {
            let v = self; // whole: the files count as in use until the work really ends
            let (seg, emb) = (v.loader)(&v.dir)?;
            let opt = Options { speakers: v.speakers, ..Options::default() };
            let turns = super::diarize(&*seg, &*emb, &v.samples, &opt, &cancel)?;
            Ok::<_, String>(join::join(&segments, &words, &turns))
        })
        .await;
        match done {
            Ok(Ok(lines)) => Json(body(&lines, &text, duration)).into_response(),
            Ok(Err(e)) => oai_err(StatusCode::BAD_GATEWAY, "engine_error", format!("The speaker models failed: {}", crate::errcode::english(&e))),
            Err(_) => oai_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "The speaker models stopped unexpectedly."),
        }
    }
}

/// The JSON of a diarized transcript.
pub(crate) fn body(lines: &[Line], text: &str, duration: f64) -> Value {
    let centi = |t: f64| (t * 100.0).round() / 100.0;
    let segments: Vec<Value> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| {
            json!({
                "type": "transcript.text.segment", "id": format!("seg_{i}"), "start": centi(l.start), "end": centi(l.end), "text": l.text,
                "speaker": l.speaker.map_or_else(|| "unknown".to_string(), join::label),
            })
        })
        .collect();
    json!({ "task": "transcribe", "duration": duration, "text": text, "segments": segments, "usage": { "type": "duration", "seconds": duration.ceil() as u64 } })
}

/// `num_speakers` of the form (a Buriti extension; the OpenAI API has no such field).
pub(crate) fn parse_speakers(v: &str) -> Result<usize, String> {
    v.parse::<usize>().ok().filter(|n| (1..=MAX_SPEAKERS).contains(n)).ok_or_else(|| format!("`num_speakers` must be a number from 1 to {MAX_SPEAKERS}."))
}

// ------------------------------------------------------------------------------------------------ the files

fn installing(st: &Shared) -> bool {
    st.downloads.list().iter().any(|p| p.id == catalog::JOB && p.state == "running")
}

async fn model_route(State(st): State<Shared>) -> Json<Value> {
    let files: Vec<Value> = catalog::FILES
        .iter()
        .map(|f| json!({ "name": f.name, "size": f.size, "license": f.license, "license_url": f.license_url, "credits": f.credits }))
        .collect();
    Json(json!({
        "job": catalog::JOB, "size": catalog::total_size(), "files": files, "installed": catalog::installed(&st.paths.models), "installing": installing(&st),
        "working": WORKING.load(Ordering::SeqCst) > 0, "max_speakers": MAX_SPEAKERS, "experimental": true,
    }))
}

async fn download_route(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let dir = catalog::folder(&st.paths.models);
    // a folder that is not complete is not an installed model: clear it so the download can start
    if dir.exists() && !catalog::installed(&st.paths.models) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let base = crate::hf::test_origin().map(|u| u.origin().ascii_serialization());
    st.downloads
        .start_folder_root("diar", "diar", st.paths.clone(), catalog::JOB.to_string(), catalog::FOLDER.to_string(), catalog::specs(base.as_deref()), None)
        .map_err(|m| (StatusCode::BAD_REQUEST, m))?;
    Ok(Json(json!({ "job": catalog::JOB })))
}

async fn delete_route(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    if WORKING.load(Ordering::SeqCst) > 0 {
        return Err((StatusCode::CONFLICT, coded("err_diar_in_use", &[], "The speaker models are working. Wait until the transcription ends.")));
    }
    if installing(&st) {
        return Err((StatusCode::CONFLICT, coded("err_in_progress", &[], "Already in progress.")));
    }
    let root = st.paths.models.join("diar");
    let mut removed = false;
    for p in [root.join(catalog::FOLDER), root.join(format!("{}.partdir", catalog::FOLDER))] {
        if std::fs::symlink_metadata(&p).is_ok() {
            removed = true;
            std::fs::remove_dir_all(&p).map_err(|e| (StatusCode::BAD_REQUEST, coded_owned("err_dl_io", vec![e.to_string()], format!("Could not read or write the file: {e}"))))?;
        }
    }
    Ok(Json(json!({ "removed": removed })))
}
