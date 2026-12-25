//! "Memory of this conversation" (DS-1) and the expert-load view (DS-6) of the chat screen (A55). Owner only: the row `/api/memory` of
//! `lan::ROUTE_CLASSES`.
//!
//! * `GET /api/memory/conversation?ctx=<n>`: the bytes the attention cache of the model set in Settings takes for `ctx` tokens, split by
//!   the kind of layer (`latent` = the compressed cache of an MLA model, `full`, `window` = sliding-window layers, `state` = recurrent
//!   state, `buffers` = the working buffers of an encoder), and next to it what a plain multi-head cache would take (every layer keeps
//!   keys and values of every head, 16-bit). The split uses the formulas of `fit::kv_bytes` (a test compares the sum of the rows with it
//!   for every branch) and the numbers equal what `Session::kv_bytes` allocates (a test on a synthetic DeepSeek-V2 model).
//!   It is an explanation, not a benchmark: it says nothing about speed.
//! * `GET /api/memory/experts`: the counts of `native::expert_load` (tokens per expert per layer of the last answer);
//!   `POST /api/memory/experts` with `{"on": bool, "reset": bool}` switches the counter and clears it. Off by default.

use axum::{body::Bytes, extract::{Query, State}, routing::get, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::fit::{Arch, EngineKind};
use crate::native::expert_load;
use crate::native::gguf::{Gguf, Value as GVal};
use crate::server::Shared;

pub fn routes() -> Router<Shared> {
    Router::new().route("/memory/conversation", get(conversation)).route("/memory/experts", get(experts_get).post(experts_post))
}

// ------------------------------------------------------------------------------------------------ pure parts (tested)

/// Planted bugs (test builds only): `BURITI_PLANT_A55_MEMPANEL=n`. 1 the compressed cache is counted in 32-bit; 2 the sliding-window
/// layers are counted for the whole context; 3 the recurrent state is counted once instead of twice (live copy and checkpoint);
/// 4 the plain multi-head number forgets the values (keys only).
#[cfg(test)]
pub(crate) fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A55_MEMPANEL").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant() -> u32 {
    0
}

/// One kind of layer and the bytes its cache takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub kind: &'static str,
    pub bytes: u64,
}

fn part(kind: &'static str, bytes: u64) -> Part {
    Part { kind, bytes }
}

/// The cache of `ctx` tokens split by the kind of layer, written from the branches of `fit::kv_bytes` (same formulas, same engine rules;
/// `the_rows_add_up_to_the_memory_plan` keeps the two together). Rows that are zero are left out.
pub fn parts(a: &Arch, ctx: u32, engine: EngineKind) -> Vec<Part> {
    let ctx = ctx as u64;
    let ring = crate::native::model::gemma4::RING_CHUNK as u64;
    let mut v: Vec<Part> = match engine {
        EngineKind::Native if a.act_per_token > 0 => vec![part("buffers", a.act_per_token * ctx * 4)],
        EngineKind::Native if a.name == "gemma4" && a.window > 0 => {
            let local = if plant() == 2 { ctx } else { ctx.min(a.window as u64 + ring) };
            vec![part("full", a.kv_full * ctx * 2), part("window", a.kv_local * local * 2)]
        }
        EngineKind::Native if a.name.starts_with("lfm") && a.window > 0 && a.kv_local > 0 => {
            let local = if plant() == 2 { ctx } else { ctx.min(a.window as u64 + ring) };
            vec![part("full", a.kv_full * ctx * 2), part("window", a.kv_local * local * 2), part("state", a.state_bytes * if plant() == 3 { 1 } else { 2 })]
        }
        EngineKind::Native => {
            let cache = crate::native::kvq8::plan_bytes(a.own_kv_elements() * ctx * 2, a.kv_q8);
            let cache = if a.mla_latent > 0 && plant() == 1 { cache * 2 } else { cache };
            vec![part(if a.mla_latent > 0 { "latent" } else { "full" }, cache), part("state", a.state_bytes * if plant() == 3 { 1 } else { 2 })]
        }
        EngineKind::Llama { .. } => {
            let local_ctx = if a.window > 0 && (a.name.starts_with("gemma") || a.name.starts_with("lfm")) { ctx.min(a.window as u64 + 512) } else { ctx };
            vec![part("full", a.kv_full * ctx * 2), part("window", a.kv_local * local_ctx * 2), part("state", a.state_bytes)]
        }
    };
    v.retain(|p| p.bytes > 0);
    v
}

/// K plus V elements one token takes when EVERY layer keeps the keys and the values of EVERY head (a plain multi-head cache), read from
/// the header: head count per layer times (key length + value length). For an MLA model the lengths of the expanded heads
/// (`*_length_mla` when the file has them). `None` when the header does not say enough.
pub fn plain_mha_elements(g: &Gguf, layers: u32) -> Option<u64> {
    let name = g.meta.get("general.architecture")?.as_str()?.to_string();
    let get = |k: &str| g.meta.get(&format!("{name}.{k}"));
    let n = layers as usize;
    let heads: Vec<u64> = per_layer(get("attention.head_count")?, n)?;
    let h0 = heads.iter().copied().find(|h| *h > 0)?;
    let emb = get("embedding_length").and_then(|v| v.as_u64());
    let klen = get("attention.key_length_mla").or_else(|| get("attention.key_length")).and_then(|v| v.as_u64()).or_else(|| emb.map(|e| e / h0))?;
    let vlen = get("attention.value_length_mla").or_else(|| get("attention.value_length")).and_then(|v| v.as_u64()).unwrap_or(klen);
    let vlen = if plant() == 4 { 0 } else { vlen };
    Some(heads.iter().map(|h| h * (klen + vlen)).sum())
}

fn per_layer(v: &GVal, n: usize) -> Option<Vec<u64>> {
    if let Some(x) = v.as_u64() {
        return Some(vec![x; n]);
    }
    let a = v.as_arr()?;
    (a.len() >= n).then(|| a.iter().take(n).map(|x| x.as_u64().unwrap_or(0)).collect())
}

/// The JSON the page shows. `plain` = the bytes of the plain multi-head cache for the same context (f16), when known.
pub fn conversation_json(model: &str, a: &Arch, ctx: u32, engine: EngineKind, plain_elements: Option<u64>) -> Value {
    let rows = parts(a, ctx, engine);
    let total: u64 = rows.iter().map(|p| p.bytes).sum();
    let plain = plain_elements.map(|e| e * ctx as u64 * 2);
    json!({
        "available": true,
        "model": model,
        "engine": if matches!(engine, EngineKind::Native) { "native" } else { "llama" },
        "ctx": ctx,
        "kv": if a.kv_q8 { "q8_0" } else { "f16" },
        "moe": a.moe,
        "rows": rows.iter().map(|p| json!({ "kind": p.kind, "bytes": p.bytes })).collect::<Vec<_>>(),
        "total": total,
        "plain": plain,
    })
}

pub fn unavailable(reason: &str) -> Value {
    json!({ "available": false, "reason": reason })
}

/// The expert counts as the page reads them: only the layers that have experts.
pub fn experts_json(on: bool, native: bool, load: &expert_load::Load) -> Value {
    let layers: Vec<Value> = load.layers.iter().enumerate().filter(|(_, l)| !l.experts.is_empty()).map(|(i, l)| json!({ "layer": i, "tokens": l.tokens, "counts": l.experts })).collect();
    json!({ "on": on, "native": native, "layers": layers })
}

/// The body of `POST /api/memory/experts`: `(on, reset)`; anything that is not an object, or a field of another type, means "no change".
pub fn parse_toggle(b: &[u8]) -> (Option<bool>, bool) {
    let Ok(Value::Object(m)) = serde_json::from_slice::<Value>(b) else { return (None, false) };
    (m.get("on").and_then(|v| v.as_bool()), m.get("reset").and_then(|v| v.as_bool()).unwrap_or(false))
}

// ------------------------------------------------------------------------------------------------ routes

#[derive(Default, Deserialize)]
struct Q {
    ctx: Option<u32>,
}

async fn conversation(State(st): State<Shared>, Query(q): Query<Q>) -> Json<Value> {
    let o = crate::fit_api::Overrides { ctx: q.ctx, ..Default::default() };
    let fc = crate::fit_api::context(&st, &o).await;
    let Ok(path) = fc.settings.model_file(&st.paths) else { return Json(unavailable("no_model")) };
    let (engine, ctx, kv_type) = (fc.engine, fc.ctx, fc.settings.kv_type.clone());
    let p2 = path.clone();
    // the header of the file is read in a blocking task (it is cached by `fit::arch_of_file` after the first time)
    let out = tokio::task::spawn_blocking(move || {
        let a = crate::fit::arch_of_file(&p2)?;
        if a.unsupported.is_some() || (a.mla_latent == 0 && a.kv_full == 0 && a.kv_local == 0 && a.state_bytes == 0 && a.act_per_token == 0) {
            return None;
        }
        let a = if engine == EngineKind::Native { (*a).clone().with_kv_type(&kv_type) } else { (*a).clone() };
        let plain = Gguf::open_header(&p2).ok().and_then(|g| plain_mha_elements(&g, a.layers));
        let name = p2.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Some(conversation_json(&name, &a, ctx, engine, plain))
    })
    .await
    .ok()
    .flatten();
    Json(out.unwrap_or_else(|| unavailable("unsupported")))
}

async fn is_native(st: &Shared) -> bool {
    crate::fallback::effective(&st.engines, &*st.settings.read().await).engine_kind == "native"
}

async fn experts_get(State(st): State<Shared>) -> Json<Value> {
    Json(experts_json(expert_load::enabled(), is_native(&st).await, &expert_load::snapshot()))
}

async fn experts_post(State(st): State<Shared>, body: Bytes) -> Json<Value> {
    let (on, reset) = parse_toggle(&body);
    if let Some(on) = on {
        expert_load::set_enabled(on);
        if !on {
            expert_load::reset();
        }
    }
    if reset {
        expert_load::reset();
    }
    Json(experts_json(expert_load::enabled(), is_native(&st).await, &expert_load::snapshot()))
}

#[cfg(test)]
mod tests;
