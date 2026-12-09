//! Idle unload of the chat model (D85): a thin layer around an [`Engine`] that stops it after some time without requests and
//! starts it again, with the same settings, on the next request. It works the same for both engines.
//!
//! While unloaded the status is `"sleeping"`. Every request path calls [`Engine::wake`] before looking at the status; the
//! capabilities of the unloaded model (vision, tools) are cached so the UI and the request checks keep seeing them.

use std::{
    pin::Pin,
    sync::{Arc, Mutex, Weak},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures_util::Stream;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
};

/// Minutes used by the automatic mode on a machine where keeping the model resident hurts.
pub const AUTO_MINUTES: u64 = 15;
/// Machines with this much RAM (MiB) or less count as low memory (8 GB sticks report a bit under 8192).
pub const LOW_RAM_MB: u64 = 8_600;

/// Minutes without requests after which the model is unloaded; 0 = keep it loaded. `setting` is `auto`, `never` or a
/// number of minutes. In `auto`: unload on a low-memory machine or when the model file takes more than a quarter of the
/// RAM; otherwise keep it. The thresholds are a heuristic, not a measurement.
pub fn idle_minutes(setting: &str, ram_total_mb: u64, model_bytes: u64) -> u64 {
    match setting {
        "never" => 0,
        "auto" => {
            let model_mb = model_bytes / (1024 * 1024);
            let tight = ram_total_mb > 0 && (ram_total_mb <= LOW_RAM_MB || model_mb > ram_total_mb / 4);
            if tight {
                AUTO_MINUTES
            } else {
                0
            }
        }
        n => n.parse().unwrap_or(0),
    }
}

/// The keep-loaded setting that applies to the model of `s` (D146): its own entry in `idle_models`, else `idle_unload`.
pub fn setting_for(s: &Settings) -> &str {
    s.idle_models.get(&crate::openai::model_id(s)).map(String::as_str).unwrap_or(&s.idle_unload)
}

/// The limit for the machine and model of these settings.
fn machine_limit(s: &Settings, paths: &Paths) -> Option<Duration> {
    let model_bytes = s.model_file(paths).ok().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    match idle_minutes(setting_for(s), sys.total_memory() / 1_048_576, model_bytes) {
        0 => None,
        m => Some(Duration::from_secs(m * 60)),
    }
}

#[derive(Clone)]
struct Cached {
    vision: Option<crate::image::VisionCaps>,
    audio: Option<crate::audio::AudioCaps>,
    tools: crate::tools::ToolSupport,
}

struct St {
    settings: Option<Settings>,
    limit: Option<Duration>,
    last: Instant,
    /// requests being served (from before the wake until the response stream is dropped)
    busy: usize,
    sleeping: Option<Cached>,
    /// bumped by start and stop, so an unload or a wake in progress notices that the user changed the engine
    generation: u64,
}

struct Core {
    inner: Arc<dyn Engine>,
    st: Mutex<St>,
    /// held while unloading or loading again, so a request never runs against a half-unloaded engine
    transition: tokio::sync::Mutex<()>,
}

impl Core {
    fn st(&self) -> std::sync::MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One watcher step: unload if nothing is running and the limit has passed.
    async fn sleep_if_idle(&self) {
        let Ok(_t) = self.transition.try_lock() else { return };
        let (limit, generation) = {
            let s = self.st();
            let Some(limit) = s.limit else { return };
            if s.busy > 0 || s.sleeping.is_some() || s.settings.is_none() || s.last.elapsed() < limit {
                return;
            }
            (limit, s.generation)
        };
        if self.inner.status().await.state != "ready" {
            self.st().last = Instant::now(); // the clock starts when the model is ready, not when it starts loading
            return;
        }
        let cached = Cached { vision: self.inner.vision(), audio: self.inner.audio(), tools: self.inner.tool_support() };
        {
            let mut s = self.st();
            if s.busy > 0 || s.generation != generation || s.last.elapsed() < limit {
                return;
            }
            s.sleeping = Some(cached);
        }
        self.inner.stop().await;
        eprintln!("[idle] model unloaded after {} s without requests; it loads again on the next one", limit.as_secs());
    }

    async fn wake_now(&self) -> Result<(), String> {
        let _t = self.transition.lock().await;
        let (settings, generation) = {
            let mut s = self.st();
            s.last = Instant::now();
            if s.sleeping.take().is_none() {
                return Ok(());
            }
            let Some(settings) = s.settings.clone() else { return Ok(()) };
            (settings, s.generation)
        };
        self.inner.start(&settings).await?;
        while self.st().generation == generation && self.inner.status().await.state == "starting" {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.st().last = Instant::now();
        Ok(())
    }
}

pub struct IdleEngine {
    core: Arc<Core>,
    paths: Paths,
    tick: Duration,
    /// replaces the limit computed from the settings (tests)
    limit_override: Option<Duration>,
    watching: std::sync::Once,
}

impl IdleEngine {
    pub fn new(inner: Arc<dyn Engine>, paths: Paths) -> Self {
        Self::with(inner, paths, Duration::from_secs(5), None)
    }

    fn with(inner: Arc<dyn Engine>, paths: Paths, tick: Duration, limit_override: Option<Duration>) -> Self {
        let st = St { settings: None, limit: None, last: Instant::now(), busy: 0, sleeping: None, generation: 0 };
        let core = Arc::new(Core { inner, st: Mutex::new(st), transition: tokio::sync::Mutex::new(()) });
        Self { core, paths, tick, limit_override, watching: std::sync::Once::new() }
    }

    fn watch(&self) {
        self.watching.call_once(|| {
            let (core, tick): (Weak<Core>, Duration) = (Arc::downgrade(&self.core), self.tick);
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(tick).await;
                    let Some(core) = core.upgrade() else { break };
                    core.sleep_if_idle().await;
                }
            });
        });
    }

    fn busy(&self) -> Busy {
        let mut s = self.core.st();
        s.busy += 1;
        REQUESTS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        s.last = Instant::now();
        Busy(self.core.clone())
    }
}

/// Requests in progress on any engine (chat, completion, transcription): the background re-indexing of documents (D148)
/// waits while this is not zero, so a scan never competes with an answer.
static REQUESTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn requests_in_progress() -> usize {
    REQUESTS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Counts one request in progress.
struct Busy(Arc<Core>);

impl Drop for Busy {
    fn drop(&mut self) {
        let _ = REQUESTS.fetch_update(std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst, |n| Some(n.saturating_sub(1)));
        let mut s = self.0.st();
        s.busy = s.busy.saturating_sub(1);
        s.last = Instant::now();
    }
}

/// The response stream keeps the engine busy until it is dropped.
struct Held {
    inner: ByteStream,
    _busy: Busy,
}

impl Stream for Held {
    type Item = <ByteStream as Stream>::Item;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

#[async_trait]
impl Engine for IdleEngine {
    fn name(&self) -> &'static str {
        self.core.inner.name()
    }

    async fn start(&self, settings: &Settings) -> Result<(), String> {
        self.watch();
        let _t = self.core.transition.lock().await;
        let limit = self.limit_override.or_else(|| machine_limit(settings, &self.paths));
        {
            let mut s = self.core.st();
            s.generation += 1;
            s.sleeping = None;
            s.settings = Some(settings.clone());
            s.limit = limit;
            s.last = Instant::now();
        }
        let r = self.core.inner.start(settings).await;
        if r.is_err() {
            self.core.st().settings = None;
        }
        r
    }

    /// Does not wait for the transition lock: Stop must work while a wake is still loading the model.
    async fn stop(&self) {
        {
            let mut s = self.core.st();
            s.generation += 1;
            s.sleeping = None;
            s.settings = None;
        }
        self.core.inner.stop().await;
    }

    async fn status(&self) -> EngineStatus {
        if self.core.st().sleeping.is_some() {
            return EngineStatus { state: "sleeping", message: None };
        }
        self.core.inner.status().await
    }

    /// Runs in its own task: a client that gives up while the model loads must not leave the engine half started.
    async fn wake(&self) -> Result<(), String> {
        let core = self.core.clone();
        tokio::spawn(async move { core.wake_now().await }).await.map_err(|e| format!("wake: {e}"))?
    }

    async fn child_pid(&self) -> Option<u32> {
        self.core.inner.child_pid().await
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        let busy = self.busy();
        self.wake().await?;
        let inner = self.core.inner.chat(req).await?;
        Ok(Box::pin(Held { inner, _busy: busy }))
    }

    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        let busy = self.busy();
        self.wake().await?;
        let inner = self.core.inner.complete(req).await?;
        Ok(Box::pin(Held { inner, _busy: busy }))
    }

    async fn transcribe(&self, job: crate::engine::TranscribeJob) -> Result<ByteStream, String> {
        let busy = self.busy();
        self.wake().await?;
        let inner = self.core.inner.transcribe(job).await?;
        Ok(Box::pin(Held { inner, _busy: busy }))
    }

    async fn embed(&self, job: crate::embeddings::EmbedJob) -> Result<crate::embeddings::EmbedOutput, String> {
        let _busy = self.busy();
        self.wake().await?;
        self.core.inner.embed(job).await
    }

    fn idle_remaining(&self) -> Option<Duration> {
        let s = self.core.st();
        if s.sleeping.is_some() || s.settings.is_none() || s.busy > 0 {
            return None;
        }
        s.limit.map(|l| l.saturating_sub(s.last.elapsed()))
    }

    fn vision(&self) -> Option<crate::image::VisionCaps> {
        if let Some(c) = &self.core.st().sleeping {
            return c.vision;
        }
        self.core.inner.vision()
    }

    fn audio(&self) -> Option<crate::audio::AudioCaps> {
        if let Some(c) = &self.core.st().sleeping {
            return c.audio.clone();
        }
        self.core.inner.audio()
    }

    fn tool_support(&self) -> crate::tools::ToolSupport {
        if let Some(c) = &self.core.st().sleeping {
            return c.tools.clone();
        }
        self.core.inner.tool_support()
    }

    fn supports_constraint(&self) -> bool {
        self.core.inner.supports_constraint()
    }

    fn count_prompt_tokens(&self, messages: &[crate::engine::ChatMsg], thinking: bool) -> Option<usize> {
        self.core.inner.count_prompt_tokens(messages, thinking)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Bytes;
    use futures_util::StreamExt;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Default)]
    struct Fake {
        loaded: AtomicBool,
        starts: AtomicUsize,
    }

    #[async_trait]
    impl Engine for Fake {
        fn name(&self) -> &'static str {
            "fake"
        }
        async fn start(&self, _: &Settings) -> Result<(), String> {
            self.starts.fetch_add(1, SeqCst);
            self.loaded.store(true, SeqCst);
            Ok(())
        }
        async fn stop(&self) {
            self.loaded.store(false, SeqCst);
        }
        async fn status(&self) -> EngineStatus {
            EngineStatus { state: if self.loaded.load(SeqCst) { "ready" } else { "stopped" }, message: None }
        }
        async fn chat(&self, _: ChatRequest) -> Result<ByteStream, String> {
            if !self.loaded.load(SeqCst) {
                return Err("not loaded".into());
            }
            Ok(Box::pin(futures_util::stream::iter(vec![Ok(Bytes::from_static(b"x"))])))
        }
        async fn complete(&self, _: CompletionRequest) -> Result<ByteStream, String> {
            Err("unused".into())
        }
    }

    const LIMIT: Duration = Duration::from_millis(150);

    fn setup() -> (Arc<Fake>, IdleEngine) {
        let fake = Arc::new(Fake::default());
        let paths = {
            let home = std::env::temp_dir().join("buriti-idle-test");
            Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home }
        };
        let engine = IdleEngine::with(fake.clone(), paths, Duration::from_millis(20), Some(LIMIT));
        (fake, engine)
    }

    fn request() -> ChatRequest {
        ChatRequest { messages: vec![], temperature: None, max_tokens: None, stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
    }

    async fn pass_the_limit() {
        tokio::time::sleep(LIMIT * 3).await;
    }

    #[tokio::test]
    async fn unloads_when_idle_and_loads_again_on_the_next_request() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst), "should have been unloaded");
        assert_eq!(engine.status().await.state, "sleeping");
        let mut stream = engine.chat(request()).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), Bytes::from_static(b"x"));
        assert_eq!(fake.starts.load(SeqCst), 2);
        assert_eq!(engine.status().await.state, "ready");
    }

    /// Several requests at once (D92): one of them finishing must not make the engine look idle.
    #[tokio::test]
    async fn never_unloads_while_any_of_several_responses_is_open() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        let first = engine.chat(request()).await.unwrap();
        let second = engine.chat(request()).await.unwrap();
        drop(first);
        pass_the_limit().await;
        assert!(fake.loaded.load(SeqCst), "unloaded while another response was still open");
        drop(second);
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst));
    }

    #[tokio::test]
    async fn never_unloads_while_a_response_is_open() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        let stream = engine.chat(request()).await.unwrap();
        pass_the_limit().await;
        assert!(fake.loaded.load(SeqCst), "unloaded during a response");
        drop(stream);
        pass_the_limit().await;
        assert!(!fake.loaded.load(SeqCst));
    }

    #[tokio::test]
    async fn stop_by_the_user_is_not_a_sleep() {
        let (fake, engine) = setup();
        engine.start(&Settings::default()).await.unwrap();
        pass_the_limit().await;
        engine.stop().await;
        assert_eq!(engine.status().await.state, "stopped");
        engine.wake().await.unwrap();
        assert!(!fake.loaded.load(SeqCst), "wake must not start an engine the user stopped");
        assert!(engine.chat(request()).await.is_err());
    }

    #[test]
    fn automatic_mode_follows_the_machine() {
        let gb = 1024 * 1024 * 1024;
        assert_eq!(idle_minutes("auto", 8_100, gb / 2), AUTO_MINUTES, "low-memory machine");
        assert_eq!(idle_minutes("auto", 32_000, 2 * gb), 0, "roomy machine, small model");
        assert_eq!(idle_minutes("auto", 16_000, 5 * gb), AUTO_MINUTES, "model above a quarter of the RAM");
        assert_eq!(idle_minutes("auto", 0, 5 * gb), 0, "unknown RAM keeps the model");
        assert_eq!(idle_minutes("never", 4_000, gb), 0);
        assert_eq!(idle_minutes("30", 64_000, gb), 30);
    }
}
