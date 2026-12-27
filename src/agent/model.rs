//! The loaded chat model behind the `Model` of the agent (A64). Every request takes the lease of the model like an editor request (`v1_swap`), only for
//! as long as it lasts, so the chat and the editors are served between two steps.

use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::Value;

use super::{Model, ModelInfo, Reply};
use crate::{
    engine::{sse_events, ByteStream, ChatMsg, ChatRequest, Engine, SamplingOpts},
    errcode::coded,
    grammar::Grammar,
    server::Shared,
};

pub struct EngineModel {
    pub st: Shared,
}

async fn held(st: &Shared) -> Result<(crate::v1_swap::Lease, Arc<dyn Engine>), String> {
    let lease = match crate::v1_swap::acquire_single(st, None).await {
        Ok(l) => l,
        Err(r) => {
            let bytes = axum::body::to_bytes(r.into_body(), 64 * 1024).await.unwrap_or_default();
            let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            let m = v["error"]["message"].as_str().unwrap_or("the model could not be used").to_string();
            return Err(coded("err_cmp_load", &[m.as_str()], format!("The model could not be loaded: {m}")));
        }
    };
    let engine = crate::sheets::api::ready_engine(st).await?;
    Ok((lease, engine))
}

/// The whole answer of a stream. Dropping the future drops the stream, which ends the generation.
pub async fn collect(s: ByteStream) -> Result<Reply, String> {
    let mut events = Box::pin(sse_events(s));
    let (mut r, mut pieces) = (Reply::default(), 0u64);
    while let Some(v) = events.next().await {
        if v.get("buriti_error").is_some_and(|e| !e.is_null()) {
            return Err(v["buriti_error"].to_string());
        }
        if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
            return Err(e["message"].as_str().or_else(|| e.as_str()).unwrap_or("the engine reported an error").to_string());
        }
        let c = &v["choices"][0];
        if let Some(t) = c["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
            r.text.push_str(t);
            pieces += 1;
        }
        if c["delta"]["reasoning_content"].as_str().is_some_and(|t| !t.is_empty()) {
            pieces += 1;
        }
        if c["finish_reason"] == "length" {
            r.cut = true;
        }
        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
            r.tokens = n;
        }
    }
    // an engine that does not say how many tokens it wrote: about one per piece
    r.tokens = r.tokens.max(pieces).max(1);
    Ok(r)
}

#[async_trait]
impl Model for EngineModel {
    async fn info(&self) -> Result<ModelInfo, String> {
        let (_lease, engine) = held(&self.st).await?;
        let s = self.st.settings.read().await.clone();
        Ok(ModelInfo { name: crate::recipes::check::loaded_name(&s).unwrap_or_default(), support: engine.tool_support(), constrain: engine.supports_constraint(), ctx: s.ctx_size as usize })
    }

    async fn count(&self, messages: &[ChatMsg]) -> usize {
        let m = messages.to_vec();
        let engine = crate::server::active(&self.st).await;
        tokio::task::spawn_blocking(move || engine.count_prompt_tokens(&m, false).unwrap_or_else(|| crate::ctxpolicy::estimate(&m))).await.unwrap_or(usize::MAX / 4)
    }

    async fn chat(&self, messages: Vec<ChatMsg>, constraint: Option<Arc<Grammar>>, max_tokens: u32) -> Result<Reply, String> {
        let (_lease, engine) = held(&self.st).await?;
        let req = ChatRequest {
            messages,
            temperature: Some(0.2),
            max_tokens: Some(max_tokens),
            stop: vec![],
            sampling: SamplingOpts { enable_thinking: Some(false), ..Default::default() },
            images: vec![],
            audios: vec![],
            constraint,
        };
        collect(engine.chat(req).await?).await
    }
}
