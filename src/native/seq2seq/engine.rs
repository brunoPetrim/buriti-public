//! The engine of the translation window: Buriti's own engine for the chat-style models (TranslateGemma) or `seq2seq` for the
//! encoder-decoder ones, chosen by the header of the file. Only the translator (`src/translate.rs`) uses it; the chat never does.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::{
    marian::{self, Marian},
    run::{self, Seq2Seq},
    t5::{self, T5},
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    native::{gguf::Gguf, NativeEngine},
};

/// The role of the only message such a model takes: `translate:<language code>[:<beams>]`, with the plain text as content.
const ROLE: &str = "translate:";

pub fn role(target: &str, beams: usize) -> String {
    format!("{ROLE}{target}:{beams}")
}

fn parse_role(role: &str) -> Option<(&str, usize)> {
    let mut it = role.strip_prefix(ROLE)?.split(':');
    let code = it.next().filter(|c| !c.is_empty())?;
    let beams = it.next().map_or(Some(1), |b| b.parse().ok())?;
    Some((code, beams.clamp(1, run::MAX_BEAMS)))
}

/// True when the file is a model of this module (only its header is read).
pub fn is_seq2seq_file(path: &std::path::Path) -> bool {
    Gguf::open_header(path).is_ok_and(|g| t5::supports(&g) || marian::supports(&g))
}

/// Loads either family.
pub fn load_model(path: &std::path::Path) -> Result<Box<dyn Seq2Seq>, String> {
    if Gguf::open_header(path).is_ok_and(|g| marian::supports(&g)) {
        return Ok(Box::new(Marian::load(path)?));
    }
    Ok(Box::new(T5::load(path)?))
}

struct Loaded {
    model: Box<dyn Seq2Seq>,
    pool: rayon::ThreadPool,
}

enum State {
    Stopped,
    Loading,
    Ready(Arc<Loaded>),
    Error(String),
}

pub struct Seq2SeqEngine {
    paths: Paths,
    state: Arc<Mutex<State>>,
    epoch: Arc<AtomicU64>,
}

fn event(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

fn chunk(delta: Value, finish: Option<&str>) -> Value {
    json!({ "object": "chat.completion.chunk", "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] })
}

/// One translation as a stream of events; `send` returns false when the reader went away.
pub fn answer(model: &dyn Seq2Seq, code: &str, beams: usize, text: &str, send: &mut dyn FnMut(Bytes) -> bool, gone: &dyn Fn() -> bool) {
    let r = model.translate(code, text, beams, &mut |e| match e {
        run::Ev::Text("") => !gone(),
        run::Ev::Text(t) => send(event(&chunk(json!({ "content": t }), None))),
        run::Ev::Progress(done, total) => send(event(&json!({ "buriti_progress": { "done": done, "total": total } }))),
    });
    match r {
        Ok(o) if o.stopped => {}
        Ok(o) => {
            let mut last = chunk(json!({}), Some(if o.cut { "length" } else { "stop" }));
            last["usage"] = json!({ "prompt_tokens": o.source_tokens, "completion_tokens": o.out_tokens, "total_tokens": o.source_tokens + o.out_tokens });
            send(event(&last));
            send(Bytes::from_static(b"data: [DONE]\n\n"));
        }
        Err(e) => {
            let v = serde_json::from_str::<Value>(&e).ok().filter(|v| v.get("code").is_some()).unwrap_or_else(|| json!({ "en": e }));
            send(event(&json!({ "buriti_error": v })));
        }
    }
}

impl Seq2SeqEngine {
    pub fn new(paths: Paths) -> Seq2SeqEngine {
        Seq2SeqEngine { paths, state: Arc::new(Mutex::new(State::Stopped)), epoch: Arc::new(AtomicU64::new(0)) }
    }

    fn set(&self, s: State) -> State {
        std::mem::replace(&mut *self.state.lock().unwrap_or_else(|e| e.into_inner()), s)
    }

    async fn load(&self, path: PathBuf, threads: usize) {
        let mine = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        drop(self.set(State::Loading));
        let (state, epoch) = (self.state.clone(), self.epoch.clone());
        tokio::task::spawn_blocking(move || {
            let t0 = std::time::Instant::now();
            let res = load_model(&path).and_then(|model| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("thread pool: {e}"))?;
                Ok(Loaded { model, pool })
            });
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            if epoch.load(Ordering::SeqCst) != mine {
                return; // stopped or replaced meanwhile
            }
            *st = match res {
                Ok(l) => {
                    eprintln!("[native] translation model loaded in {:.1}s ({threads} threads)", t0.elapsed().as_secs_f32());
                    State::Ready(Arc::new(l))
                }
                Err(e) => State::Error(e),
            };
        });
    }
}

#[async_trait]
impl Engine for Seq2SeqEngine {
    fn name(&self) -> &'static str {
        "Buriti (own engine, translation models)"
    }

    async fn start(&self, s: &Settings) -> Result<(), String> {
        let path = s.model_file(&self.paths)?;
        let threads = if s.threads > 0 { s.threads as usize } else { crate::native::threadtune::auto_threads() };
        self.load(path, threads).await;
        Ok(())
    }

    async fn stop(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        drop(self.set(State::Stopped)); // a running translation keeps the model until it sees the closed channel
        crate::native::release_heap_after_unload();
    }

    async fn status(&self) -> EngineStatus {
        match &*self.state.lock().unwrap_or_else(|e| e.into_inner()) {
            State::Stopped => EngineStatus { state: "stopped", message: None },
            State::Loading => EngineStatus { state: "starting", message: None },
            State::Ready(_) => EngineStatus { state: "ready", message: None },
            State::Error(e) => EngineStatus { state: "error", message: Some(e.clone()) },
        }
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        let loaded = match &*self.state.lock().unwrap_or_else(|e| e.into_inner()) {
            State::Ready(l) => l.clone(),
            _ => return Err("The translation model is not loaded.".to_string()),
        };
        let msg = req.messages.into_iter().next().ok_or("nothing to translate")?;
        let (code, beams) = parse_role(&msg.role).map(|(c, b)| (c.to_string(), b)).ok_or("this model only translates; it cannot chat")?;
        let (tx, mut rx) = mpsc::channel::<Bytes>(64);
        tokio::task::spawn_blocking(move || {
            let gone = || tx.is_closed();
            loaded.pool.install(|| answer(&*loaded.model, &code, beams, &msg.content, &mut |b| tx.blocking_send(b).is_ok(), &gone));
        });
        Ok(Box::pin(stream::poll_fn(move |cx| rx.poll_recv(cx)).map(Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>)))
    }

    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("this model only translates; it cannot complete text".to_string())
    }
}

/// The engine behind the translation window: starts the one that fits the file and keeps at most one of the two loaded.
pub struct TranslationEngine {
    native: NativeEngine,
    seq: Seq2SeqEngine,
    paths: Paths,
    /// the seq2seq engine is the current one
    is_seq: AtomicBool,
    /// the own engine was started and not stopped since (its `stop` also touches state shared with the chat, so it is not called for nothing)
    native_up: AtomicBool,
}

impl TranslationEngine {
    pub fn new(paths: Paths) -> TranslationEngine {
        TranslationEngine { native: NativeEngine::new(paths.clone()), seq: Seq2SeqEngine::new(paths.clone()), paths, is_seq: AtomicBool::new(false), native_up: AtomicBool::new(false) }
    }

    fn current(&self) -> &dyn Engine {
        if self.is_seq.load(Ordering::SeqCst) {
            &self.seq
        } else {
            &self.native
        }
    }
}

#[async_trait]
impl Engine for TranslationEngine {
    fn name(&self) -> &'static str {
        self.current().name()
    }

    async fn start(&self, s: &Settings) -> Result<(), String> {
        let path = s.model_file(&self.paths)?;
        let seq = tokio::task::spawn_blocking(move || is_seq2seq_file(&path)).await.unwrap_or(false);
        if seq {
            if self.native_up.swap(false, Ordering::SeqCst) {
                self.native.stop().await;
            }
            self.is_seq.store(true, Ordering::SeqCst);
            self.seq.start(s).await
        } else {
            if self.is_seq.swap(false, Ordering::SeqCst) {
                self.seq.stop().await;
            }
            self.native_up.store(true, Ordering::SeqCst);
            self.native.start(s).await
        }
    }

    async fn stop(&self) {
        if self.is_seq.load(Ordering::SeqCst) {
            self.seq.stop().await;
        } else {
            self.native_up.store(false, Ordering::SeqCst);
            self.native.stop().await;
        }
    }

    async fn status(&self) -> EngineStatus {
        self.current().status().await
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.current().chat(req).await
    }

    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        self.current().complete(req).await
    }

    fn typed_translation(&self) -> bool {
        self.current().typed_translation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a64_mt_role_carries_the_language_and_the_beams() {
        assert_eq!(parse_role(&role("pt-BR", 1)), Some(("pt-BR", 1)));
        assert_eq!(parse_role(&role("zh-Hant", 3)), Some(("zh-Hant", 3)));
        assert_eq!(parse_role("translate:ja"), Some(("ja", 1)));
        assert_eq!(parse_role("translate:ja:99"), Some(("ja", run::MAX_BEAMS)), "the beams are limited");
        assert_eq!(parse_role("translate:ja:0"), Some(("ja", 1)));
        for bad in ["user", "translate:", "translate:ja:x", ""] {
            assert_eq!(parse_role(bad), None, "{bad}");
        }
    }
}
