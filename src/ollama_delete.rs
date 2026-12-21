//! `DELETE /api/delete` in the Ollama format (A35-DECIDE, ROADMAP item 64b): `{"model": "<name>"}` (the older `{"name": ...}` too).
//!
//! What a name can be, in this order:
//! 1. a NAMED model (`named_models.rs`): only the entry is removed, the base model is never touched;
//! 2. a model file of the models folder (`x.gguf`, a split model by its first part, or a catalog id): the file with all its shards, its
//!    companion `mmproj`, its provenance note and the leftovers of an interrupted download are removed, exactly like the Models tab.
//!
//! Never a user file outside `buriti-data` (a model "pointed" by path is not in the models folder and is not found here): the name must
//! be a plain `.gguf` file name (no separator, no `..`), it must be listed by the models folder with that exact spelling, and only the
//! models folder is ever joined with it. The model that is loaded now (or held by a resident extra that is answering) is refused with 409.
//! Answers: 200 with an empty body; 404 `{"error": "model '<x>' not found"}`; 400 for a bad body or name; 409 for the model in use.
//!
//! The route is owner-only: `lan::classify` treats `/api/delete` as `Manage` (loopback only, 403 from the network), and the Ollama
//! `guard` still requires the API key.

use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::Value;

use crate::{config::valid_model_name, ollama::err, server::Shared};

/// Test only: `BURITI_PLANT_A35_DECIDE=<n>` plants defect `n` (1 to 8 here, 9 in `lan.rs`, 11 to 13 in `named_models.rs`, 14 to 16 in `v1_swap.rs`); never true outside the tests.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A35_DECIDE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

fn not_found(name: &str) -> Response {
    if plant(4) {
        return StatusCode::OK.into_response(); // planted: a model that does not exist is "deleted"
    }
    err(StatusCode::NOT_FOUND, format!("model '{name}' not found"))
}

/// The name of the request: `model`, else the older `name`. `Err` = a message for a 400.
fn requested(v: &Value) -> Result<String, &'static str> {
    let pick = |k: &str| v.get(k).filter(|x| !x.is_null());
    let given = pick("model").or_else(|| if plant(7) { None } else { pick("name") });
    match given {
        None => Err("`model` is required."),
        Some(Value::String(s)) => {
            let s = s.trim();
            let s = s.strip_suffix(":latest").unwrap_or(s);
            if s.is_empty() {
                Err("`model` is required.")
            } else {
                Ok(s.to_string())
            }
        }
        Some(_) => Err("`model` must be a string."),
    }
}

/// Is `name` listed by the models folder with exactly this spelling (a case-insensitive file system would also open `A.GGUF` for `a.gguf`)?
fn listed(dir: &std::path::Path, name: &str) -> bool {
    std::fs::read_dir(dir).is_ok_and(|rd| rd.filter_map(|e| e.ok()).any(|e| e.file_name().to_str() == Some(name)))
}

/// The file name of the models folder that `s` stands for: a `.gguf` name as given, or the file of a catalog id.
fn file_for(s: &str) -> Option<String> {
    if s.to_ascii_lowercase().ends_with(".gguf") {
        return Some(s.to_string());
    }
    crate::catalog::find(s).map(|e| e.file.to_string())
}

/// `DELETE /api/delete`
pub async fn delete_model(State(st): State<Shared>, raw: Bytes) -> Response {
    let v = match serde_json::from_slice::<Value>(&raw) {
        Ok(v) if v.is_object() => v,
        Ok(_) => return err(StatusCode::BAD_REQUEST, "The body must be a JSON object."),
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("Invalid JSON: {e}")),
    };
    let asked = match requested(&v) {
        Ok(s) => s,
        Err(m) => return err(StatusCode::BAD_REQUEST, m),
    };
    // 1. a named model: the entry goes, the base model stays
    match crate::named_models::remove(&st.paths, &asked) {
        Ok(true) => return StatusCode::OK.into_response(),
        Ok(false) => {}
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
    // 2. a file of the models folder
    let Some(name) = file_for(&asked) else { return not_found(&asked) };
    if (!valid_model_name(&name) && !plant(1)) || crate::hfmodel::folder::is_mlx_name(&name) {
        return if name.contains('/') || name.contains('\\') || name.contains("..") || name.contains('\0') {
            err(StatusCode::BAD_REQUEST, format!("'{asked}' is not a model name (use a .gguf file name of the models folder)."))
        } else {
            not_found(&asked)
        };
    }
    let dir = st.paths.models.clone();
    if crate::split::is_later_shard(&name) || !listed(&dir, &name) {
        return not_found(&asked);
    }
    let files = crate::split::files_of(&dir, &name);
    if files.is_empty() {
        return not_found(&asked);
    }
    let group: Vec<String> = crate::split::names_of(&name).unwrap_or_else(|| vec![name.clone()]);
    let in_use = || err(StatusCode::CONFLICT, format!("model '{asked}' is loaded now; load another model first, then delete it"));
    {
        let s = st.settings.read().await;
        if !plant(2) && !s.model.is_empty() && group.iter().any(|n| n.eq_ignore_ascii_case(&s.model)) {
            return in_use();
        }
    }
    // an extra resident model that holds the files leaves first; one that is answering keeps them
    if !crate::resident::release(&st, &group).await {
        return in_use();
    }
    for (i, f) in files.iter().enumerate() {
        if plant(5) && i > 0 {
            break; // planted: only the first file goes (the other shards, the companion and the note stay)
        }
        if let Err(e) = std::fs::remove_file(f) {
            return err(StatusCode::INTERNAL_SERVER_ERROR, format!("could not remove '{asked}': {e}"));
        }
    }
    if plant(8) {
        return (StatusCode::OK, "{}").into_response(); // planted: the answer must have an empty body
    }
    StatusCode::OK.into_response()
}
