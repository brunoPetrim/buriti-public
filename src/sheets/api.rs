//! Routes of the spreadsheet questions (A24-SHEETS). They are API routes behind the session token and the loopback `Host` check, and they are OWNER
//! ONLY: the private-network gate refuses them (`lan::classify`, A25-SHEETCHILD). The file is read in a child process (`child.rs`). Nothing is written to disk:
//! the file bytes come in the request body, the typed table stays in memory (at most `MAX_TABLES` at a time, under a random id) and the question is
//! answered with the model that is loaded.
//!
//! - `POST /api/sheets/open?name=<file name>&sheet=<sheet>&header=<true|false>`: body = the bytes of a `.csv`, `.tsv`, `.txt` or `.xlsx` file (up to 10 MB).
//!   Returns the id, the sheets, the columns with their types and three sample rows (what the model will be told).
//! - `POST /api/sheets/ask` `{id, question}`: the model writes a query, the program checks and runs it and returns the answer (see `ask::Answer`).
//! - `POST /api/sheets/close` `{id}`: forgets a table.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Query, State},
    http::StatusCode,
    routing::post,
    Json, Router,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    ask::{self, Answer, Model},
    Table, MAX_FILE_BYTES,
};
use crate::{
    engine::{ChatMsg, ChatRequest, Engine, SamplingOpts},
    errcode::coded,
    grammar::Grammar,
    recipes::api::{sse_piece, Piece},
    server::{active, Shared},
    sheetq::RunLimits,
};

type ApiErr = (StatusCode, String);

/// Longest time one question may take (the model answers a short query; a slow machine needs minutes, not hours).
const ASK_TIMEOUT: Duration = Duration::from_secs(300);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/sheets/open", post(open).layer(DefaultBodyLimit::disable()))
        .route("/sheets/ask", post(ask_route).layer(DefaultBodyLimit::max(64 * 1024)))
        .route("/sheets/close", post(close).layer(DefaultBodyLimit::max(4 * 1024)))
}

fn fail(e: String) -> ApiErr {
    let code = match crate::errcode::code_of(&e).as_deref() {
        Some("err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_sheet_unknown") => StatusCode::NOT_FOUND,
        _ => StatusCode::BAD_REQUEST,
    };
    (code, e)
}

fn table_json(id: &str, t: &Table) -> Value {
    json!({
        "id": id,
        "label": t.label,
        "sheet": t.sheet,
        "sheets": t.sheets,
        "header": t.header,
        "rows": t.rows,
        "first_row": t.first_row,
        "columns": t.cols.iter().map(|c| json!({"name": c.name, "type": c.ty.name()})).collect::<Vec<_>>(),
        "sample": t.sample(ask::SAMPLE_ROWS),
    })
}

#[derive(Deserialize)]
struct OpenQuery {
    name: Option<String>,
    sheet: Option<String>,
    header: Option<bool>,
}

async fn open(Query(q): Query<OpenQuery>, body: Body) -> Result<Json<Value>, ApiErr> {
    let bytes = axum::body::to_bytes(body, MAX_FILE_BYTES + 1).await.map_err(|_| fail(super::err_too_big()))?;
    let name = q.name.unwrap_or_default();
    let sheet = q.sheet.filter(|s| !s.trim().is_empty());
    let header = q.header;
    // reading is CPU work and may hold a few hundred MB for a big workbook: off the async executor, and in a child process (A25-SHEETCHILD)
    let t = tokio::task::spawn_blocking(move || super::child::open_isolated(&bytes, &name, sheet.as_deref(), header))
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "The spreadsheet could not be read: internal failure".to_string()))?
        .map_err(fail)?;
    let json = {
        let id = super::store_put(t);
        let t = super::store_get(&id).ok_or_else(|| fail(super::err_unknown_table()))?;
        table_json(&id, &t)
    };
    Ok(Json(json))
}

#[derive(Deserialize)]
struct IdBody {
    id: String,
}

async fn close(Json(b): Json<IdBody>) -> Json<Value> {
    super::store_drop(&b.id);
    Json(json!({"ok": true}))
}

// ------------------------------------------------------------------------------------------------ the real model

/// The loaded engine asked like a chat without history, with the grammar of the query language when the engine applies one.
pub struct EngineModel {
    pub engine: Arc<dyn Engine>,
}

#[async_trait]
impl Model for EngineModel {
    async fn complete(&self, messages: &[(String, String)], grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        engine_complete(&self.engine, messages, grammar, 700).await
    }
}

/// One deterministic answer of the engine, without thinking, at most `max_tokens` long (also used by the program screen, `crate::interp::api`).
pub(crate) async fn engine_complete(engine: &Arc<dyn Engine>, messages: &[(String, String)], grammar: Option<Arc<Grammar>>, max_tokens: u32) -> Result<String, String> {
    let req = ChatRequest {
        messages: messages.iter().map(|(r, c)| ChatMsg { role: r.clone(), content: c.clone() }).collect(),
        temperature: Some(0.0),
        max_tokens: Some(max_tokens),
        stop: vec![],
        sampling: SamplingOpts { enable_thinking: Some(false), seed: Some(1), ..Default::default() },
        images: vec![],
        audios: vec![],
        constraint: grammar,
    };
    let mut s = engine.chat(req).await?;
    let mut buf: Vec<u8> = vec![];
    let mut text = String::new();
    loop {
        match s.next().await {
            None => break,
            Some(Err(e)) => return Err(e.to_string()),
            Some(Ok(b)) => {
                buf.extend_from_slice(&b);
                while let Some(pos) = buf.iter().position(|&c| c == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    match sse_piece(String::from_utf8_lossy(&line).trim())? {
                        Piece::Text(t) => text.push_str(&t),
                        Piece::Done => return Ok(text),
                        Piece::Skip => {}
                    }
                    if text.chars().count() > ask::MAX_REPLY_CHARS {
                        return Ok(text);
                    }
                }
            }
        }
    }
    if !buf.is_empty() {
        if let Piece::Text(t) = sse_piece(String::from_utf8_lossy(&buf).trim())? {
            text.push_str(&t);
        }
    }
    Ok(text)
}

#[cfg(test)]
pub(crate) static TEST_MODEL: std::sync::Mutex<Option<Arc<dyn Model>>> = std::sync::Mutex::new(None);

async fn model_for(st: &Shared) -> Result<Arc<dyn Model>, String> {
    #[cfg(test)]
    {
        if let Some(m) = TEST_MODEL.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Ok(m);
        }
    }
    Ok(Arc::new(EngineModel { engine: ready_engine(st).await? }))
}

/// The engine of the loaded chat model, woken up; the coded error when no model is ready.
pub(crate) async fn ready_engine(st: &Shared) -> Result<Arc<dyn Engine>, String> {
    let engine = active(st).await;
    engine.wake().await?;
    if engine.status().await.state != "ready" {
        return Err(coded("err_engine_not_ready", &[], "The engine is not ready."));
    }
    Ok(engine)
}

#[derive(Deserialize)]
struct AskBody {
    id: String,
    question: String,
}

pub fn answer_json(a: &Answer) -> Value {
    json!({
        "query": serde_json::from_str::<Value>(&a.query_json).unwrap_or(Value::Null),
        "plain": a.plain,
        "answer": a.text,
        "columns": a.columns.iter().map(|(n, t)| json!({"name": n, "type": t})).collect::<Vec<_>>(),
        "rows": a.rows,
        "total_rows": a.total_rows,
        "matched": a.matched,
        "scanned": a.scanned,
        "used": a.used.iter().map(|u| json!({"row": u.row, "cells": u.cells})).collect::<Vec<_>>(),
        "retried": a.retried,
        "repairs": a.repairs,
        "warnings": a.warnings,
        "cols_used": a.cols_used.iter().map(|c| json!({"name": c.name, "type": c.ty, "roles": c.roles})).collect::<Vec<_>>(),
        "table_rows": a.table_rows,
        "choose": a.choose.as_ref().map(|c| json!({"word": c.word, "options": c.options.iter().map(|(n, t)| json!({"name": n, "type": t})).collect::<Vec<_>>()})),
    })
}

async fn ask_route(State(st): State<Shared>, Json(b): Json<AskBody>) -> Result<Json<Value>, ApiErr> {
    let t = super::store_get(&b.id).ok_or_else(|| fail(super::err_unknown_table()))?;
    let model = model_for(&st).await.map_err(fail)?;
    let q = b.question.clone();
    let run = async move { ask::ask(&t, &q, model.as_ref(), &RunLimits::default()).await };
    let a = match tokio::time::timeout(ASK_TIMEOUT, run).await {
        Ok(r) => r.map_err(fail)?,
        Err(_) => return Err(fail(coded("err_sheet_timeout", &[], "The model took too long to write the query and was stopped."))),
    };
    Ok(Json(answer_json(&a)))
}
