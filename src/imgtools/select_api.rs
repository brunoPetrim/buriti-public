//! Routes of "select an object" (a70). They are registered in `api.rs` and are OWNER-only like the rest of `/api/imgtools` (`lan.rs`).
//!
//! * `POST /api/imgtools/select/open`    `{ path | data, name? }` starts a job (kind `select`) that reads the picture; its id is the id of the open
//!   picture and `/api/imgtools/file/{id}/source` gives the picture. ONE picture is open at a time on a server
//! * `POST /api/imgtools/select/points`  `{ id, points: [{ x, y, on }], pick? }` (pixels of the picture) gives the mask as a small PNG in base64;
//!   `pick` 0 is the suggestion with the best score, 1 and 2 are the others
//! * `POST /api/imgtools/select/save`    the same fields and `{ what: "cutout" | "mask", out_dir? }` writes a new file, never over another
//! * `POST /api/imgtools/select/close`   `{ id }` lets the picture and the model go

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc, Mutex, OnceLock},
};

use axum::{extract::State, http::StatusCode, Json};
use serde_json::{json, Value};

use crate::{errcode::coded_owned, server::Shared};

use super::{
    api::{budget_of, err, free_ram_bytes, memory_err, model_err, prepare_input, register, resolve_out_dir, too_large, write_err, ApiErr, Job, ToolBody},
    catalog::{self, Kind},
    decode, outfile, pixels, pngout,
    select::{self, OnnxSelLoader, Opened, Point, SelLoader},
    REMOVEBG_MAX_PIXELS,
};

/// The longest side of the mask the page gets.
const PREVIEW: usize = 1024;

/// The open picture of a server.
#[derive(Clone)]
struct Slot {
    id: String,
    stem: String,
    /// the folder the picture came from
    parent: Option<PathBuf>,
    open: Arc<Opened>,
}

fn slots() -> &'static Mutex<HashMap<u16, Slot>> {
    static S: OnceLock<Mutex<HashMap<u16, Slot>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Lets the open picture of a server go.
pub(super) fn forget(port: u16) {
    slots().lock().unwrap_or_else(|e| e.into_inner()).remove(&port);
}

fn slot_of(port: u16, id: &str) -> Result<Slot, ApiErr> {
    let s = slots().lock().unwrap_or_else(|e| e.into_inner()).get(&port).filter(|s| s.id == id).cloned();
    s.ok_or_else(|| err(StatusCode::NOT_FOUND, "err_imgt_sel_gone", vec![], "This picture is no longer open. Open it again."))
}

// ------------------------------------------------------------------------------------------------ the work (no HTTP)

/// Decodes the picture, checks the memory and lets the first graph read it. `progress(done, total)`.
pub(super) fn open_picture(bytes: &[u8], encoder: &std::path::Path, decoder: &std::path::Path, loader: &dyn SelLoader, budget: u64, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Opened, String> {
    progress(0, 3);
    let img = decode::decode_full(bytes).map_err(|e| coded_owned("err_imgt_decode", vec![e.clone()], format!("Cannot read the picture: {e}")))?;
    let px = img.w * img.h;
    if px > REMOVEBG_MAX_PIXELS {
        return Err(too_large(img.w, img.h, REMOVEBG_MAX_PIXELS));
    }
    let need = select::MODEL_BYTES + px as u64 * 3;
    if need > budget {
        return Err(memory_err(need, budget));
    }
    let o = Opened::new(img, encoder, decoder, loader, cancel, &|d| progress(d, 3)).map_err(model_err)?;
    progress(3, 3);
    Ok(o)
}

/// One suggestion for the points: the candidates, which of them, and how many there are.
fn suggestion(o: &Opened, points: &[Point], pick: usize) -> Result<(select::Masks, usize, usize), String> {
    let m = o.masks(points, &AtomicBool::new(false)).map_err(model_err)?;
    let order = select::ranking(&m.scores);
    let which = order[pick % order.len()];
    Ok((m, which, order.len()))
}

/// The answer to `points`.
pub(super) fn preview(o: &Opened, points: &[Point], pick: usize) -> Result<Value, String> {
    let (m, which, count) = suggestion(o, points, pick)?;
    let (w, h) = select::preview_size(o.img.w, o.img.h, PREVIEW);
    let mask = select::mask_at(&m, which, w, h);
    let covered = mask.iter().filter(|&&v| v == 1).count();
    let grey: Vec<u8> = mask.iter().map(|&v| v * 255).collect();
    let png = pngout::encode_gray(&grey, w, h).map_err(write_err)?;
    Ok(json!({
        "width": w, "height": h, "png": crate::audio::b64_encode(&png), "pick": pick % count, "suggestions": count, "score": m.scores[which],
        "covered": 100.0 * covered as f64 / (w * h) as f64,
    }))
}

/// Writes the cut-out (`cutout = true`) or the black and white mask as a new PNG file.
pub(super) fn save(o: &Opened, points: &[Point], pick: usize, cutout: bool, dir: &std::path::Path, stem: &str) -> Result<PathBuf, String> {
    let (m, which, _) = suggestion(o, points, pick)?;
    let (w, h) = (o.img.w, o.img.h);
    let mask = select::mask_at(&m, which, w, h);
    if !mask.contains(&1) {
        return Err(coded_owned("err_imgt_sel_empty", vec![], "Nothing is selected yet. Add a point on the object."));
    }
    let (suffix, png) = if cutout {
        let rgba = pixels::compose_rgba(&o.img, &select::soft_alpha(&mask, w, h)).map_err(write_err)?;
        ("_cutout", pngout::encode_rgba(&rgba, w, h))
    } else {
        let grey: Vec<u8> = mask.iter().map(|&v| v * 255).collect();
        ("_objmask", pngout::encode_gray(&grey, w, h))
    };
    outfile::write_unique(dir, stem, suffix, "png", &png.map_err(write_err)?).map_err(write_err)
}

// ------------------------------------------------------------------------------------------------ routes

pub(super) async fn open_route(State(st): State<Shared>, Json(b): Json<ToolBody>) -> Result<Json<Value>, ApiErr> {
    let e = catalog::for_kind(Kind::Select);
    if !catalog::is_installed(&st.paths.models, e) {
        return Err(err(StatusCode::BAD_REQUEST, "err_imgt_not_installed", vec![], "Download the model of this tool first."));
    }
    let (bytes, stem, parent) = tokio::task::spawn_blocking(move || prepare_input(&b)).await.map_err(|_| super::api::err_input())??;
    let bytes = Arc::new(bytes);
    let job = Job::new(Kind::Select, e.id, &stem, 1, bytes.clone());
    register(st.port, job.clone()).map_err(|_| err(StatusCode::CONFLICT, "err_imgt_busy", vec![], "A picture tool is already running. Wait until it ends or stop it."))?;
    forget(st.port); // the picture that was open goes first: its memory is needed now
    let budget = budget_of(free_ram_bytes(st.port));
    let (encoder, decoder) = (catalog::file_path(&st.paths.models, e), catalog::folder_of(&st.paths.models, e.id).join(catalog::SAM_DECODER));
    let (j, port) = (job.clone(), st.port);
    tokio::task::spawn_blocking(move || {
        let r = open_picture(&bytes, &encoder, &decoder, &OnnxSelLoader, budget, &j.cancel, &|d, t| j.progress(d, t));
        let r = r.map(|open| {
            let size = (open.img.w, open.img.h);
            let slot = Slot { id: j.id.clone(), stem, parent, open: Arc::new(open) };
            slots().lock().unwrap_or_else(|e| e.into_inner()).insert(port, slot);
            (None, None, size.0, size.1)
        });
        j.finish_with(r);
    });
    Ok(Json(job.status_json()))
}

#[derive(serde::Deserialize)]
pub(super) struct PointsBody {
    id: String,
    points: Vec<Point>,
    #[serde(default)]
    pick: usize,
    what: Option<String>,
    out_dir: Option<String>,
}

fn check_points(o: &Opened, points: &[Point]) -> Result<(), ApiErr> {
    if select::points_ok(points, o.img.w, o.img.h) {
        return Ok(());
    }
    let max = select::MAX_POINTS.to_string();
    Err(err(StatusCode::BAD_REQUEST, "err_imgt_sel_points", vec![max.clone()], format!("Put between 1 and {max} points inside the picture.")))
}

fn failed() -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, model_err("the work stopped".to_string()))
}

pub(super) async fn points_route(State(st): State<Shared>, Json(b): Json<PointsBody>) -> Result<Json<Value>, ApiErr> {
    let s = slot_of(st.port, &b.id)?;
    check_points(&s.open, &b.points)?;
    let v = tokio::task::spawn_blocking(move || preview(&s.open, &b.points, b.pick)).await.map_err(|_| failed())?;
    v.map(Json).map_err(|e| (StatusCode::BAD_REQUEST, e))
}

pub(super) async fn save_route(State(st): State<Shared>, Json(b): Json<PointsBody>) -> Result<Json<Value>, ApiErr> {
    let s = slot_of(st.port, &b.id)?;
    check_points(&s.open, &b.points)?;
    let cutout = b.what.as_deref() != Some("mask");
    let dir = resolve_out_dir(b.out_dir.as_deref(), s.parent.clone())?;
    let p = tokio::task::spawn_blocking(move || save(&s.open, &b.points, b.pick, cutout, &dir, &s.stem)).await.map_err(|_| failed())?;
    let p = p.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(Json(json!({ "out_path": p.display().to_string(), "out_name": p.file_name().map(|n| n.to_string_lossy().to_string()) })))
}

#[derive(serde::Deserialize)]
pub(super) struct CloseBody {
    id: String,
}

pub(super) async fn close_route(State(st): State<Shared>, Json(b): Json<CloseBody>) -> Json<Value> {
    let mut m = slots().lock().unwrap_or_else(|e| e.into_inner());
    let closed = m.get(&st.port).is_some_and(|s| s.id == b.id);
    if closed {
        m.remove(&st.port);
    }
    Json(json!({ "closed": closed }))
}
