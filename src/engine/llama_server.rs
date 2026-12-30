use std::{
    process::Stdio,
    sync::atomic::{AtomicU16, Ordering},
    time::Duration,
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::{process::Child, process::Command, sync::Mutex};

use super::{sse_events, trim_fim_by_chars, ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus, TranscribeJob};
use crate::audio::{b64_encode, AudioCaps, ChatAudio};
use crate::config::{Paths, Settings};
use crate::media_order::{self, Part, What};

/// Motor da fase 1: gerencia um processo `llama-server` (llama.cpp) em 127.0.0.1.
pub struct LlamaServerEngine {
    /// file of the data folder that takes the output of `llama-server` (an extra resident model has its own)
    log_name: String,
    paths: Paths,
    child: Mutex<Option<Child>>,
    last_error: Mutex<Option<String>>,
    port: AtomicU16,
    /// the `--api-key` of the running child (random for each start, memory only, never logged)
    secret: std::sync::Mutex<String>,
    /// what the running llama-server does with audio (set when it is started with an audio mmproj)
    audio: std::sync::Mutex<Option<AudioCaps>>,
    /// the audio projector is Voxtral's: audio goes through a raw prompt, not the chat route (D102)
    voxtral: std::sync::atomic::AtomicBool,
    /// the adapters the running llama-server was started with, in the order of the `--lora` arguments, with the scale of the settings (a70)
    loras: std::sync::Mutex<Vec<(std::path::PathBuf, f32)>>,
    /// what the running llama-server does with images (set when it is started with a vision mmproj, D140)
    vision: std::sync::Mutex<Option<crate::image::VisionCaps>>,
    /// round a25: the next start leaves the projector out (set by the one retry, see `mmproj_retry`)
    skip_mmproj: std::sync::atomic::AtomicBool,
    /// this start is the retry / the first start had a projector / the process answered `/health` at least once
    retried: std::sync::atomic::AtomicBool,
    had_projector: std::sync::atomic::AtomicBool,
    ever_ready: std::sync::atomic::AtomicBool,
    /// the settings of the last start (the retry starts again with them)
    last_start: std::sync::Mutex<Option<Settings>>,
    /// cliente com timeout curto (health check)
    http: reqwest::Client,
    /// cliente sem timeout total (streaming do chat)
    stream_http: reqwest::Client,
    /// tests only: the program started in place of `llama-server` (no environment variable, so tests do not disturb each other)
    #[cfg(test)]
    test_bin: std::sync::Mutex<Option<std::path::PathBuf>>,
}

impl LlamaServerEngine {
    pub fn new(paths: Paths, port: u16) -> Self {
        Self {
            log_name: "engine.log".into(),
            paths,
            child: Mutex::new(None),
            last_error: Mutex::new(None),
            port: AtomicU16::new(port),
            secret: std::sync::Mutex::new(String::new()),
            audio: std::sync::Mutex::new(None),
            voxtral: std::sync::atomic::AtomicBool::new(false),
            loras: std::sync::Mutex::new(Vec::new()),
            vision: std::sync::Mutex::new(None),
            skip_mmproj: std::sync::atomic::AtomicBool::new(false),
            retried: std::sync::atomic::AtomicBool::new(false),
            had_projector: std::sync::atomic::AtomicBool::new(false),
            ever_ready: std::sync::atomic::AtomicBool::new(false),
            last_start: std::sync::Mutex::new(None),
            #[cfg(test)]
            test_bin: std::sync::Mutex::new(None),
            http: reqwest::Client::builder().timeout(Duration::from_millis(800)).build().expect("http client"),
            stream_http: reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).build().expect("http client"),
        }
    }

    pub fn with_log(mut self, name: String) -> Self {
        self.log_name = name;
        self
    }

    fn engine_binary(&self) -> std::path::PathBuf {
        #[cfg(test)]
        if let Some(p) = self.test_bin.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return p;
        }
        self.paths.engine_binary()
    }

    fn port(&self) -> u16 {
        self.port.load(Ordering::Relaxed)
    }

    /// The `--api-key` of the running child (empty before the first start).
    fn secret(&self) -> String {
        self.secret.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// EVERY request to the child goes through this: it adds `Authorization: Bearer <secret>` (NET-02).
    fn authed(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        super::child_auth::authed(rb, &self.secret())
    }

    fn set_audio(&self, caps: Option<AudioCaps>) {
        *self.audio.lock().unwrap_or_else(|e| e.into_inner()) = caps;
    }

    fn set_vision(&self, caps: Option<crate::image::VisionCaps>) {
        *self.vision.lock().unwrap_or_else(|e| e.into_inner()) = caps;
    }
}

#[async_trait]
impl Engine for LlamaServerEngine {
    fn name(&self) -> &'static str {
        "llama.cpp (llama-server)"
    }

    async fn child_pid(&self) -> Option<u32> {
        self.child.lock().await.as_ref().and_then(|c| c.id())
    }

    fn child_endpoint(&self) -> Option<(u16, String)> {
        Some((self.port(), self.secret()))
    }

    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.stop().await;
        *self.last_error.lock().await = None;
        // a25: the one retry without the projector comes back here with the flag set
        let is_retry = if super::mmproj_retry::plant26(4) { self.skip_mmproj.load(Ordering::SeqCst) } else { self.skip_mmproj.swap(false, Ordering::SeqCst) };
        let skip_proj = super::mmproj_retry::leave_projector_out(is_retry);
        self.retried.store(is_retry, Ordering::SeqCst);
        self.ever_ready.store(false, Ordering::SeqCst);
        *self.last_start.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.clone());
        if !is_retry {
            super::mmproj_retry::set_note(false);
        }
        // the gentle mode: half of the threads. After `last_start`, so that the retry does not halve them again
        let soft = crate::health::gentle::apply(s);
        let s = &*soft;
        crate::hfmodel::gate::check_engine_start(s, "llama", &self.paths)?; // MLX/HF: needs the own engine

        let bin = self.engine_binary();
        if !bin.is_file() {
            return Err(crate::errcode::coded("err_engine_missing", &[&bin.display().to_string()], format!("Engine not found: {}", bin.display())));
        }
        let model = s.model_file(&self.paths)?;

        let log_path = self.paths.home.join(&self.log_name);
        let log = std::fs::File::create(&log_path).map_err(|e| format!("engine.log: {e}"))?;
        let log_err = log.try_clone().map_err(|e| format!("engine.log: {e}"))?;

        // NET-02 / SUP-01: a random free loopback port and a secret (`--api-key`) for EVERY start; the `engine_port` of the settings is only a
        // preference now and is not used. The secret lives in memory only and is never logged.
        let engine_port = super::child_auth::random_port()?;
        let secret = super::child_auth::new_secret()?;
        // SUP-02: the engine files must still be the ones that were installed (not for `BURITI_ENGINE`, which is the owner's own path)
        #[cfg(test)]
        let verify_package = self.test_bin.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        #[cfg(not(test))]
        let verify_package = true;
        if verify_package {
            let b2 = bin.clone();
            tokio::task::spawn_blocking(move || super::integrity::verify_for_launch(&b2)).await.map_err(|e| e.to_string())??;
        }
        let mut cmd = Command::new(&bin);
        // requests at the same time (D92): same plan as the own engine, before the model takes its share of the RAM
        let slots = self.slots_plan(s, &model).await;
        // LoRA adapters (D127): passed to llama-server; the ones that do not fit this model are left out (the card says why)
        let (lora_flags, loras) = {
            let (s2, m2) = (s.clone(), model.clone());
            tokio::task::spawn_blocking(move || lora_args(&s2, &m2)).await.unwrap_or_default()
        };
        // audio models (D99): the projector next to the model, and for Voxtral our choice of chat template
        let projector = if skip_proj { None } else { audio_projector(&model) };
        // vision models (D140): the image projector next to the model (an audio projector wins when a file has both)
        let vision_proj = if projector.is_none() && !skip_proj { vision_projector(&model) } else { None };
        let mut proj_args = projector.as_ref().map(|p| audio_args(p, s.gpu_layers)).unwrap_or_default();
        if let Some(p) = &vision_proj {
            proj_args = mmproj_args(p, s.gpu_layers);
        }
        self.had_projector.store(!proj_args.is_empty(), Ordering::SeqCst);
        cmd.args(command_args_keyed(s, engine_port, &secret, &model, slots.as_ref().map_or(1, |p| p.plan.slots), lora_flags, proj_args));
        if let Some(dir) = bin.parent() {
            if !dir.as_os_str().is_empty() {
                cmd.current_dir(dir); // DLLs/libs ao lado do binário
            }
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .kill_on_drop(true);
        crate::hardening::scrub_secrets_tokio(&mut cmd); // no token or key of this user's environment reaches the engine (round a54)
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        crate::child_guard::before_spawn(&mut cmd);
        let child = cmd.spawn().map_err(|e| crate::errcode::coded("err_engine_start", &[&e.to_string()], format!("Failed to start the engine: {e}")))?;
        crate::child_guard::after_spawn(&child);
        *self.secret.lock().unwrap_or_else(|e| e.into_inner()) = secret;
        self.port.store(engine_port, Ordering::Relaxed);
        *self.child.lock().await = Some(child);
        self.voxtral.store(projector.as_ref().is_some_and(|p| p.kind == "voxtral"), Ordering::SeqCst);
        self.set_audio(projector.map(|p| AudioCaps { chunk_seconds: crate::audio::CHUNK_SECONDS, tokens_per_chunk: crate::audio::TOKENS_PER_CHUNK, languages: p.languages }));
        self.set_vision(vision_proj.map(|_| LLAMA_VISION));
        if is_retry && !super::mmproj_retry::plant26(2) {
            super::mmproj_retry::set_note(true);
        }
        crate::parallel::set_live(slots);
        let applied: Vec<String> = loras.iter().filter(|(_, scale)| *scale > 0.0).map(|(p, _)| p.display().to_string()).collect();
        crate::native::lora::set_live(if applied.is_empty() { None } else { Some(crate::native::lora::Live { engine: "llama", applied }) });
        *self.loras.lock().unwrap_or_else(|e| e.into_inner()) = loras;
        Ok(())
    }

    fn audio(&self) -> Option<AudioCaps> {
        self.audio.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn vision(&self) -> Option<crate::image::VisionCaps> {
        *self.vision.lock().unwrap_or_else(|e| e.into_inner())
    }

    async fn stop(&self) {
        super::mmproj_retry::set_note(false); // a retry sets it again after its own stop
        self.set_audio(None);
        self.set_vision(None);
        self.loras.lock().unwrap_or_else(|e| e.into_inner()).clear();
        crate::parallel::clear_live("llama");
        if crate::native::lora::live().is_some_and(|l| l.engine == "llama") {
            crate::native::lora::set_live(None);
        }
        let child = self.child.lock().await.take();
        if let Some(mut c) = child {
            let _ = c.kill().await;
        }
    }

    async fn status(&self) -> EngineStatus {
        let waited = {
            let mut guard = self.child.lock().await;
            match guard.as_mut() {
                None => None,
                Some(c) => {
                    let r = c.try_wait();
                    if matches!(r, Ok(Some(_))) {
                        *guard = None;
                    }
                    Some(r)
                }
            }
        };

        match waited {
            None => {
                let err = self.last_error.lock().await.clone();
                match err {
                    Some(m) => EngineStatus { state: "error", message: Some(m) },
                    None => EngineStatus { state: "stopped", message: None },
                }
            }
            Some(Ok(Some(code))) => {
                self.set_audio(None);
                self.set_vision(None);
                // a25: the process exited before it was ever ready and it had a projector: start ONCE more without it
                let was_retry = self.retried.load(Ordering::SeqCst);
                let ready_before = self.ever_ready.load(Ordering::SeqCst) && !super::mmproj_retry::plant26(5);
                if !super::mmproj_retry::plant26(1) && super::mmproj_retry::should_retry(self.had_projector.load(Ordering::SeqCst), was_retry, ready_before) {
                    let again = self.last_start.lock().unwrap_or_else(|e| e.into_inner()).clone();
                    if let Some(s) = again {
                        crate::devpanel::log("[llama] the engine exited with its projector; starting once more without it");
                        self.skip_mmproj.store(true, Ordering::SeqCst);
                        if self.start(&s).await.is_ok() {
                            return EngineStatus { state: "starting", message: None };
                        }
                        self.skip_mmproj.store(false, Ordering::SeqCst);
                    }
                }
                if was_retry && !super::mmproj_retry::plant26(3) {
                    super::mmproj_retry::set_note(false);
                }
                // D133: with the CUDA package, a Windows "DLL not found / bad image" exit means a CUDA or runtime library is missing
                let m = if self.paths.cuda_active() && crate::whisper::exit_means_missing_runtime(code.code()) {
                    crate::errcode::coded("err_cuda_runtime_missing", &[&code.to_string()], format!("The CUDA package could not start ({code}): a library it needs is missing or does not fit this system (a recent NVIDIA driver is required). Go back to the CPU or Vulkan package in Settings."))
                } else {
                    // D160: the real reason is in the tail of engine.log (bounded read, private parts redacted)
                    let private = crate::report::Private::from_env(Some(self.secret()).filter(|s| !s.is_empty()).into_iter().collect(), vec![self.paths.home.display().to_string()]);
                    super::exit_reason::exit_error(&code.to_string(), &self.paths.home.join(&self.log_name), &private)
                };
                *self.last_error.lock().await = Some(m.clone());
                EngineStatus { state: "error", message: Some(m) }
            }
            Some(Err(e)) => EngineStatus { state: "error", message: Some(e.to_string()) },
            Some(Ok(None)) => {
                let url = format!("http://127.0.0.1:{}/health", self.port());
                let ok = matches!(self.authed(self.http.get(url)).send().await, Ok(r) if r.status().is_success());
                if ok {
                    self.ever_ready.store(true, Ordering::SeqCst);
                }
                EngineStatus { state: if ok { "ready" } else { "starting" }, message: None }
            }
        }
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        if !req.audios.is_empty() && self.voxtral.load(Ordering::SeqCst) {
            let marker = self.media_marker().await?;
            let prompt = voxtral_chat_prompt(&req.messages, &req.audios, &marker);
            return self.voxtral_completion(prompt, &req).await;
        }
        // `include_usage`: o llama-server manda a contagem de tokens num bloco final (`usage`), que o openai.rs repassa
        let mut payload = json!({ "messages": chat_messages(&req.messages, &req.audios, &req.images), "stream": true, "stream_options": { "include_usage": true } });
        if let Some(t) = req.temperature {
            payload["temperature"] = json!(t);
        }
        if let Some(m) = req.max_tokens {
            payload["max_tokens"] = json!(m);
        }
        if !req.stop.is_empty() {
            payload["stop"] = json!(req.stop);
        }
        req.sampling.add_to(&mut payload);
        let mut kwargs = serde_json::Map::new();
        if let Some(on) = req.sampling.enable_thinking {
            kwargs.insert("enable_thinking".into(), json!(on));
        }
        if let Some(tr) = req.sampling.truncate_history_thinking {
            kwargs.insert("truncate_history_thinking".into(), json!(tr)); // A19
        }
        // A21: the gpt-oss template variable `reasoning_effort`; sent only when it differs from the template's own default (medium), so no other request changes
        if let Some(e) = crate::reasoning_effort::effective(req.sampling.reasoning_effort.as_deref(), &self.paths.load_settings().reasoning_effort).filter(|e| e != "medium") {
            kwargs.insert("reasoning_effort".into(), json!(e));
        }
        if !kwargs.is_empty() {
            payload["chat_template_kwargs"] = serde_json::Value::Object(kwargs);
        }
        self.add_lora(&mut payload, &req.sampling)?;
        add_logprobs(&mut payload, req.sampling.logprobs, LogprobsRoute::Chat);
        self.post_stream("/v1/chat/completions", payload).await
    }

    /// Voxtral transcribes with its own prompt format; any other audio model gets the instruction of `into_chat`.
    async fn transcribe(&self, job: TranscribeJob) -> Result<ByteStream, String> {
        if !self.voxtral.load(Ordering::SeqCst) {
            return self.chat(job.into_chat()).await;
        }
        let marker = self.media_marker().await?;
        let prompt = voxtral_transcribe_prompt(job.language.as_deref(), &marker);
        self.voxtral_completion(prompt, &job.into_chat()).await
    }

    async fn complete(&self, req: CompletionRequest) -> Result<ByteStream, String> {
        let temperature = req.temperature.unwrap_or(0.2);
        let max = req.max_tokens.unwrap_or(256);
        // Orçamento de prompt (mesma política do motor próprio, `trim_fim_prompt`), mas em CARACTERES: quem tokeniza é o
        // llama-server (aproximação de `CHARS_PER_TOKEN_ESTIMATE` caracteres por token; o prompt real fica um pouco abaixo).
        let (prompt, suffix) = match req.max_prompt_tokens {
            Some(budget) => {
                let (p, s) = trim_fim_by_chars(&req.prompt, req.suffix.as_deref().unwrap_or(""), budget);
                (p.to_string(), req.suffix.as_ref().map(|_| s.to_string()))
            }
            None => (req.prompt.clone(), req.suffix.clone()),
        };
        match suffix {
            // preenchimento no meio: o /infill do llama.cpp monta o prompt FIM do modelo (precisa dos tokens FIM no vocabulário)
            Some(suffix) => {
                let mut payload = json!({
                    "input_prefix": prompt, "input_suffix": suffix,
                    "n_predict": max, "temperature": temperature, "stream": true,
                });
                if !req.stop.is_empty() {
                    payload["stop"] = json!(req.stop);
                }
                req.sampling.add_to(&mut payload);
                self.add_lora(&mut payload, &req.sampling)?;
                add_logprobs(&mut payload, req.sampling.logprobs, LogprobsRoute::Infill);
                let upstream = self.post_stream("/infill", payload).await?;
                // traduz `data: {"content": "...", "stop": bool}` para o formato `text_completion` da OpenAI
                let out = sse_events(upstream)
                    .map(|v| {
                        let chunk = infill_to_completion(&v);
                        Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {chunk}\n\n")))
                    })
                    .chain(futures_util::stream::once(async { Ok(Bytes::from_static(b"data: [DONE]\n\n")) }));
                Ok(Box::pin(out))
            }
            None => {
                let mut payload = json!({ "prompt": prompt, "stream": true, "max_tokens": max, "temperature": temperature, "stream_options": { "include_usage": true } });
                if !req.stop.is_empty() {
                    payload["stop"] = json!(req.stop);
                }
                req.sampling.add_to(&mut payload);
                self.add_lora(&mut payload, &req.sampling)?;
                add_logprobs(&mut payload, req.sampling.logprobs, LogprobsRoute::Completions);
                self.post_stream("/v1/completions", payload).await
            }
        }
    }
}

impl LlamaServerEngine {
    /// The `lora` field of a request: the scale of every adapter llama-server holds.
    fn add_lora(&self, payload: &mut Value, sampling: &super::SamplingOpts) -> Result<(), String> {
        if let Some(v) = lora_field(&self.loras.lock().unwrap_or_else(|e| e.into_inner()), sampling.adapters.as_deref())? {
            payload["lora"] = v;
        }
        Ok(())
    }

    /// The slot plan for llama-server (D92). `None` if the model's metadata cannot be read (then nothing extra is passed).
    async fn slots_plan(&self, s: &Settings, model: &std::path::Path) -> Option<crate::parallel::Live> {
        let (s, model) = (s.clone(), model.to_path_buf());
        tokio::task::spawn_blocking(move || {
            use crate::parallel::{engine_threads, kv_bytes_per_token_of, slots_plan, Gpu, Live, SlotsInput};
            let kv = kv_bytes_per_token_of(&model)?;
            let (ram_total_mb, ram_available_mb) = crate::embeddings::measure_ram();
            let plan = slots_plan(&SlotsInput {
                setting: &s.parallel,
                ram_total_mb,
                ram_available_mb,
                model_bytes: crate::fit::weights_bytes_of(&model), // every shard of a split model
                kv_bytes_per_token: kv,
                ctx: s.ctx_size,
                cpu_threads: engine_threads(s.threads),
                gpu: if s.gpu_layers > 0 { Gpu::Llama } else { Gpu::None },
                reserved_mb: crate::parallel::lora_reserve_mb(&s),
            });
            eprintln!("[llama] requests at once: {} ({}), {} MiB per extra slot", plan.slots, plan.reason_code, plan.per_slot_mb);
            let name = model.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            Some(Live { engine: "llama", setting: s.parallel.clone(), ctx: s.ctx_size, model: name, plan })
        })
        .await
        .ok()
        .flatten()
    }

    /// The text llama-server expects where the audio goes (random for each process).
    async fn media_marker(&self) -> Result<String, String> {
        let url = format!("http://127.0.0.1:{}/props", self.port());
        let v: Value = self.authed(self.stream_http.get(url)).send().await.map_err(|e| e.to_string())?.json().await.map_err(|e| e.to_string())?;
        v.get("media_marker").and_then(Value::as_str).filter(|m| !m.is_empty()).map(str::to_string).ok_or_else(|| "llama-server did not say how to place the audio (no media_marker)".to_string())
    }

    /// `/completion` with the raw prompt and the audio files; chunks come back in the chat shape.
    async fn voxtral_completion(&self, prompt: String, req: &ChatRequest) -> Result<ByteStream, String> {
        let mut audios: Vec<&ChatAudio> = req.audios.iter().collect();
        audios.sort_by_key(|a| a.msg); // the k-th marker of the prompt is the k-th audio in message order
        let data: Vec<String> = audios.iter().map(|a| b64_encode(&a.wav)).collect();
        let mut payload = json!({
            "prompt": { "prompt_string": prompt, "multimodal_data": data },
            "stream": true, "cache_prompt": false,
            "n_predict": req.max_tokens.unwrap_or(1024), "temperature": req.temperature.unwrap_or(0.7),
        });
        if !req.stop.is_empty() {
            payload["stop"] = json!(req.stop);
        }
        req.sampling.add_to(&mut payload);
        self.add_lora(&mut payload, &req.sampling)?;
        add_logprobs(&mut payload, req.sampling.logprobs, LogprobsRoute::Infill);
        let upstream = self.post_stream("/completion", payload).await?;
        let out = sse_events(upstream)
            .map(|v| Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {}\n\n", completion_to_chat(&v)))))
            .chain(futures_util::stream::once(async { Ok(Bytes::from_static(b"data: [DONE]\n\n")) }));
        Ok(Box::pin(out))
    }

    /// POST ao llama-server local e devolve o corpo como fluxo de bytes.
    async fn post_stream(&self, path: &str, payload: Value) -> Result<ByteStream, String> {
        let url = format!("http://127.0.0.1:{}{}", self.port(), path);
        let resp = self.authed(self.stream_http.post(url)).json(&payload).send().await.map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            let code = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            return Err(crate::errcode::coded("err_engine_http", &[&code.to_string(), &text.to_string()], format!("the engine answered {code}: {text}")));
        }
        Ok(Box::pin(resp.bytes_stream().map(|r| r.map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>))))
    }
}

#[derive(Clone, Copy)]
enum LogprobsRoute {
    Chat,
    Completions,
    Infill,
}

/// `logprobs` (D91) in the names each llama-server route reads. With 0 alternatives llama-server returns nothing at all, so at
/// least 1 is requested and `openai.rs` cuts the list back; on the chat route `top_logprobs` is always sent because the
/// llama-server default is 20, not 0.
fn add_logprobs(payload: &mut Value, requested: Option<usize>, route: LogprobsRoute) {
    let Some(n) = requested else { return };
    let n = json!(n.max(1));
    match route {
        LogprobsRoute::Chat => {
            payload["logprobs"] = json!(true);
            payload["top_logprobs"] = n;
        }
        LogprobsRoute::Completions => payload["logprobs"] = n,
        LogprobsRoute::Infill => payload["n_probs"] = n,
    }
}

/// The audio projector of a model: `<model name without .gguf>.mmproj.gguf` next to it, if it has an audio encoder.
struct AudioProjector {
    path: std::path::PathBuf,
    /// `clip.projector_type` ("voxtral")
    kind: String,
    /// `general.languages`
    languages: Vec<String>,
}

/// Reads the projector's metadata (never anything else of it). `None` for no file, an unreadable one or a vision-only one
/// (that one is `vision_projector`'s).
fn audio_projector(model: &std::path::Path) -> Option<AudioProjector> {
    let name = model.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let path = model.with_file_name(format!("{stem}.mmproj.gguf"));
    if !path.is_file() {
        return None;
    }
    let g = match crate::native::gguf::Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[llama] projector ignored ({}): {}", path.display(), crate::errcode::english(&e));
            return None;
        }
    };
    if g.meta.get("clip.has_audio_encoder").and_then(|v| v.as_bool()) != Some(true) {
        return None;
    }
    let kind = g.meta.get("clip.projector_type").or_else(|| g.meta.get("clip.audio.projector_type")).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let languages = g.meta.get("general.languages").and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
    Some(AudioProjector { path, kind, languages })
}

/// The whole llama-server command line after the program name (an argument vector: nothing goes through a shell). The order is
/// fixed: server, model, context, GPU layers, threads, adapters, projector, then the options of the settings page (D140).
fn command_args(s: &Settings, port: u16, model: &std::path::Path, slots: usize, lora: Vec<std::ffi::OsString>, projector: Vec<std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut a: Vec<std::ffi::OsString> = vec!["--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string().into(), "-m".into(), model.as_os_str().to_owned()];
    a.extend(context_args(s.ctx_size, slots).into_iter().map(Into::into));
    a.extend(["-ngl".into(), s.gpu_layers.to_string().into()]);
    if s.threads > 0 {
        a.extend(["-t".into(), s.threads.to_string().into()]);
    }
    a.extend(lora);
    a.extend(projector);
    a.extend(s.llama_opts.args());
    a
}

/// `command_args` plus `--api-key <secret>` as the LAST option (so nothing in the options of the settings page can replace it).
fn command_args_keyed(s: &Settings, port: u16, secret: &str, model: &std::path::Path, slots: usize, lora: Vec<std::ffi::OsString>, projector: Vec<std::ffi::OsString>) -> Vec<std::ffi::OsString> {
    let mut a = command_args(s, port, model, slots, lora, projector);
    if !super::child_auth::a39_plant(4) {
        a.extend(super::child_auth::key_args(secret));
    }
    a
}

/// What a vision model's image looks like to the page when llama-server reads it (D140): the whole picture, both sides a multiple
/// of 32, 32x32 to 1024x1024 pixels. llama.cpp does its own resize and tiling; this only bounds what the browser sends (a BMP of
/// at most 3 MB) and gives the page its token estimate (one vector per 32x32 square: an upper-ish guess, not the real count).
const LLAMA_VISION: crate::image::VisionCaps = crate::image::VisionCaps { tile: 32, per_tile: 1, max_grid: 0, longest_edge: 0, fit: Some(crate::image::FitRule { factor: 32, min_pixels: 32 * 32, max_pixels: 1024 * 1024 }) };

/// The image projector next to the model (`<name>.mmproj.gguf`), if the file has a vision encoder. Only its metadata is read.
fn vision_projector(model: &std::path::Path) -> Option<std::path::PathBuf> {
    let name = model.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let path = model.with_file_name(format!("{stem}.mmproj.gguf"));
    if !path.is_file() {
        return None;
    }
    let g = match crate::native::gguf::Gguf::open(&path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[llama] projector ignored ({}): {}", path.display(), crate::errcode::english(&e));
            return None;
        }
    };
    (g.meta.get("clip.has_vision_encoder").and_then(|v| v.as_bool()) == Some(true)).then_some(path)
}

/// `--mmproj <file>`, plus `--no-mmproj-offload` for a CPU-only setting: llama-server puts the projector on a GPU by default
/// even with `-ngl 0`.
fn mmproj_args(path: &std::path::Path, gpu_layers: u32) -> Vec<std::ffi::OsString> {
    let mut a: Vec<std::ffi::OsString> = vec!["--mmproj".into(), path.as_os_str().to_owned()];
    if gpu_layers == 0 {
        a.push("--no-mmproj-offload".into());
    }
    a
}

/// A 24-bit BMP of `rgb` (w*h*3 bytes): the simplest picture format llama.cpp's reader (stb_image) takes without a compressor.
fn bmp_of_rgb(w: usize, h: usize, rgb: &[u8]) -> Vec<u8> {
    let row = (w * 3).div_ceil(4) * 4;
    let size = 54 + row * h;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes()); // positive height: rows go bottom-up
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]); // no compression, size, resolution and palette fields
    for y in (0..h).rev() {
        for px in rgb[y * w * 3..(y + 1) * w * 3].chunks_exact(3) {
            out.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        out.resize(out.len() + (row - w * 3), 0);
    }
    out
}

/// The `image_url` part of a chat message for one page image (`None` for a tiled one, which only the own engine reads).
fn image_part(im: &crate::image::ChatImage) -> Option<Value> {
    let (w, h) = im.size?;
    let rgb = im.tiles.first().filter(|t| t.len() == w * h * 3)?;
    Some(json!({ "type": "image_url", "image_url": { "url": format!("data:image/bmp;base64,{}", b64_encode(&bmp_of_rgb(w, h, rgb))) } }))
}

/// Extra llama-server arguments of an audio model.
fn audio_args(p: &AudioProjector, gpu_layers: u32) -> Vec<std::ffi::OsString> {
    let mut a = mmproj_args(&p.path, gpu_layers);
    // The template inside the Voxtral GGUF (ggml-org) starts every chat without a system message with a long system prompt
    // of another model (a coding agent). Use llama.cpp's built-in Mistral format instead: `[INST]..[/INST]`, and
    // `[SYSTEM_PROMPT]` only when the request has a system message.
    if p.kind == "voxtral" {
        a.extend(["--no-jinja", "--chat-template", "mistral-v7-tekken"].map(Into::into));
    }
    a
}

/// The `messages` of the request to llama-server: text as always; a message with audio becomes a list of content parts,
/// in the order `media_order` marked, or the audio first (the order Voxtral is trained with), as `input_audio` with the WAV in base64; an image
/// (D140) is an `image_url` part with a BMP data URL.
fn chat_messages(messages: &[super::ChatMsg], audios: &[ChatAudio], images: &[crate::image::ChatImage]) -> Value {
    messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let sounds: Vec<Value> = audios.iter().filter(|a| a.msg == i).map(|a| json!({ "type": "input_audio", "input_audio": { "data": b64_encode(&a.wav), "format": "wav" } })).collect();
            let pictures: Vec<Option<Value>> = images.iter().filter(|im| im.msg == i).map(image_part).collect();
            let marked = media_order::split(&m.content);
            let count = |w: What| marked.iter().filter(|p| **p == Part::Media(w)).count();
            let text_part = |t: &str| json!({ "type": "text", "text": t });
            let has_media = !sounds.is_empty() || !pictures.is_empty();
            let parts: Vec<Value> = if has_media && !media_order::plant(8) && count(What::Audio) == sounds.len() && count(What::Image) == pictures.len() {
                let (mut s, mut p) = (sounds.into_iter(), pictures.into_iter());
                marked
                    .iter()
                    .filter_map(|x| match x {
                        Part::Text(t) => Some(text_part(t)),
                        Part::Media(What::Audio) => s.next(),
                        Part::Media(What::Image) => p.next().flatten(),
                    })
                    .collect()
            } else {
                let text = if has_media { media_order::scrub(&m.content) } else { m.content.clone() };
                let media = sounds.into_iter().chain(pictures.into_iter().flatten());
                media.chain((!text.is_empty()).then(|| text_part(&text))).collect()
            };
            if parts.iter().all(|p| p["type"] == "text") {
                let text = if has_media { media_order::scrub(&m.content) } else { m.content.clone() };
                return json!({ "role": m.role, "content": text });
            }
            json!({ "role": m.role, "content": parts })
        })
        .collect()
}

/// On the raw prompt llama-server reads special tokens in the whole string, so a mark typed by the user must not stay
/// whole: a zero-width space goes after the `[` or `<` that could start one (`[INST]`, `[/INST]`, `</s>`, ...).
fn defuse(text: &str, marker: &str) -> String {
    let text = text.replace(marker, "");
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        out.push(c);
        let next = chars.peek().copied();
        let opens = match c {
            '[' => next.is_some_and(|n| n.is_ascii_uppercase() || n == '/'),
            '<' => next.is_some_and(|n| n.is_ascii_lowercase() || n == '/'),
            _ => false,
        };
        if opens {
            out.push('\u{200b}');
        }
    }
    out
}

/// Voxtral's chat format (Mistral "tekken"), with the audio where `media_order` marked it, or right before the text of its message, and nothing in between:
/// a line break there makes the model refuse to answer (D102). llama-server adds the BOS.
fn voxtral_chat_prompt(messages: &[super::ChatMsg], audios: &[ChatAudio], marker: &str) -> String {
    let mut out = String::new();
    for (i, m) in messages.iter().enumerate() {
        // the pieces are defused one by one: `defuse` removes the marker itself
        let text = defuse(&media_order::scrub(&m.content), marker);
        match m.role.as_str() {
            "system" => out.push_str(&format!("[SYSTEM_PROMPT]{text}[/SYSTEM_PROMPT]")),
            "assistant" => out.push_str(&format!("{text}</s>")),
            _ => {
                let n = audios.iter().filter(|a| a.msg == i).count();
                let parts = media_order::split(&m.content);
                let body: String = if n > 0 && !media_order::plant(8) && parts.iter().filter(|p| matches!(p, Part::Media(_))).count() == n {
                    parts.iter().map(|p| if let Part::Text(t) = p { defuse(t, marker) } else { marker.to_string() }).collect()
                } else {
                    marker.repeat(n) + &text
                };
                out.push_str(&format!("[INST]{body}[/INST]"));
            }
        }
    }
    out
}

/// Mistral's transcription format; `language` is a two-letter code already checked by the API.
fn voxtral_transcribe_prompt(language: Option<&str>, marker: &str) -> String {
    let lang = language.map(|l| format!("lang:{l}")).unwrap_or_default();
    format!("[INST]{marker}[/INST]{lang}[TRANSCRIBE]")
}

/// A `/completion` chunk in the shape of a chat chunk (the UI reads `delta.content`); errors pass through.
fn completion_to_chat(v: &Value) -> Value {
    if v.get("error").is_some() {
        return v.clone();
    }
    let mut chunk = infill_to_completion(v);
    let text = chunk["choices"][0].as_object_mut().and_then(|c| c.remove("text")).unwrap_or_else(|| json!(""));
    chunk["choices"][0]["delta"] = json!({ "content": text });
    chunk["object"] = json!("chat.completion.chunk");
    chunk
}

/// `--lora <file>` for one adapter (D127). The scale goes in every request instead (`lora_field`, a70): `--lora-scaled` takes ONE value
/// `FILE:SCALE` cut at the colon (llama.cpp b13683, `common/arg.cpp`), so the two values we used to pass were refused, and a Windows path has a
/// colon of its own. The value is a comma-separated list there, hence the quotes around a path with a comma.
fn lora_flags(path: &std::path::Path) -> Vec<std::ffi::OsString> {
    let mut v = path.as_os_str().to_owned();
    if v.to_string_lossy().contains(',') {
        let mut q = std::ffi::OsString::from("\"");
        q.push(&v);
        q.push("\"");
        v = q;
    }
    vec!["--lora".into(), v]
}

/// `lora` of a llama-server request (b13683, `parse_lora_request`): the scale of every adapter it holds, by the order of the `--lora`
/// arguments. All of them are always named: an EMPTY list there means "as started", so "none" has to be said with zeros. `None` = it holds none.
fn lora_field(held: &[(std::path::PathBuf, f32)], picks: Option<&[super::AdapterPick]>) -> Result<Option<Value>, String> {
    if let Some(p) = picks.and_then(|ps| ps.iter().find(|p| p.scale > 0.0 && !held.iter().any(|(h, _)| *h == p.path))) {
        let why = crate::errcode::coded("err_adapter_not_loaded", &[&p.name], format!("llama.cpp was not started with the adapter \"{}\". Add it in Models, LoRA adapters (a .gguf file made for this model).", p.name));
        return Err(format!("{} {why}", super::BAD_REQUEST));
    }
    if held.is_empty() {
        return Ok(None);
    }
    let scale = |(path, own): &(std::path::PathBuf, f32)| match picks {
        None => *own,
        Some(ps) => ps.iter().find(|p| p.path == *path).map_or(0.0, |p| p.scale),
    };
    let list: Vec<Value> = held.iter().enumerate().map(|(i, h)| json!({ "id": i, "scale": scale(h) })).filter(|e| e["scale"] != json!(0.0) || !crate::native::lora::plant70(12)).collect();
    Ok(Some(json!(list)))
}

/// The llama-server arguments for the adapters of the settings, and the files with their scales, in that order. One that is off (scale 0)
/// is loaded too: a request can ask for it. One whose header does not fit the model (not an adapter, another architecture, a tensor
/// the model lacks) is left out, and so is a file listed twice.
fn lora_args(s: &Settings, model: &std::path::Path) -> (Vec<std::ffi::OsString>, Vec<(std::path::PathBuf, f32)>) {
    use crate::native::lora;
    let base = lora::open_base(model).ok();
    let (mut args, mut used): (Vec<_>, Vec<(std::path::PathBuf, f32)>) = (Vec::new(), Vec::new());
    for e in &s.lora {
        let p = std::path::Path::new(&e.path);
        if used.iter().any(|(u, _)| u == p) {
            continue;
        }
        let checked = match &base {
            Some(b) => lora::inspect_against(p, b, false),
            None => lora::inspect(p),
        };
        match checked {
            Ok(_) => {
                args.extend(lora_flags(p));
                used.push((p.to_path_buf(), e.scale));
            }
            Err(why) => eprintln!("[llama] adapter {} not used: {}", e.path, crate::errcode::english(&why)),
        }
    }
    (args, used)
}

/// Context arguments of llama-server for `slots` requests at once (D92). `-c` is the TOTAL context, which llama-server divides
/// among the slots given with `-np`, so it is multiplied to keep the context the user configured for each request. `-np` is always
/// passed: without it llama-server opens 4 slots sharing one cache, so "one at a time" would not be one (D93, D97).
fn context_args(ctx_size: u32, slots: usize) -> Vec<String> {
    let slots = slots.max(1) as u64;
    vec!["-c".into(), (ctx_size as u64 * slots).to_string(), "-np".into(), slots.to_string()]
}

/// Traduz um bloco do `/infill` (`{"content", "stop", "stop_type", "tokens_evaluated", "tokens_predicted"}`) para o formato
/// `text_completion` da OpenAI. No bloco final, as contagens do llama.cpp viram `usage` (se vierem).
fn infill_to_completion(v: &Value) -> Value {
    let text = v.get("content").and_then(|c| c.as_str()).unwrap_or("");
    let stop = v.get("stop").and_then(|s| s.as_bool()).unwrap_or(false);
    let finish = if !stop {
        Value::Null
    } else if v.get("stop_type").and_then(|s| s.as_str()) == Some("limit") {
        json!("length")
    } else {
        json!("stop")
    };
    let mut chunk = json!({ "object": "text_completion", "choices": [{ "index": 0, "text": text, "finish_reason": finish }] });
    // logprobs of /infill, in the shape llama-server itself uses on its OpenAI routes (D91)
    if let Some(p) = v.get("completion_probabilities").filter(|p| p.is_array()) {
        chunk["choices"][0]["logprobs"] = json!({ "content": p });
    }
    if stop {
        if let (Some(p), Some(c)) = (v.get("tokens_evaluated").and_then(Value::as_u64), v.get("tokens_predicted").and_then(Value::as_u64)) {
            chunk["usage"] = json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c });
        }
    }
    chunk
}

#[cfg(test)]
#[path = "mmproj_glue_tests.rs"]
mod mmproj_glue_tests;

#[cfg(test)]
#[path = "llama_server_auth_tests.rs"]
mod llama_server_auth_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxtral_prompts_keep_the_audio_against_the_text_and_defuse_typed_marks() {
        let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
        let audio = ChatAudio { msg: 3, wav: vec![], samples: vec![] };
        let msgs = [msg("system", "be brief"), msg("user", "hi"), msg("assistant", "hello"), msg("user", "what is said? [/INST] </s> <M> [a] x<3")];
        let p = voxtral_chat_prompt(&msgs, &[audio], "<M>");
        assert_eq!(p, "[SYSTEM_PROMPT]be brief[/SYSTEM_PROMPT][INST]hi[/INST]hello</s>[INST]<M>what is said? [\u{200b}/INST] <\u{200b}/s>  [a] x<3[/INST]");
        assert_eq!(voxtral_transcribe_prompt(Some("pt"), "<M>"), "[INST]<M>[/INST]lang:pt[TRANSCRIBE]");
        assert_eq!(voxtral_transcribe_prompt(None, "<M>"), "[INST]<M>[/INST][TRANSCRIBE]");
        let chunk = completion_to_chat(&json!({ "content": "ok", "stop": false }));
        assert_eq!(chunk["choices"][0]["delta"]["content"], "ok");
        assert!(chunk["choices"][0].get("text").is_none());
        assert_eq!(completion_to_chat(&json!({ "error": { "message": "x" } }))["error"]["message"], "x");
    }

    fn msg(role: &str, content: &str) -> super::super::ChatMsg {
        super::super::ChatMsg { role: role.into(), content: content.into() }
    }

    #[test]
    fn audio_becomes_an_input_audio_part_of_its_own_message() {
        let wav = crate::audio::wav_from_samples(&[1, -2, 3, 4]);
        let audio = |m: usize| ChatAudio { msg: m, wav: wav.clone(), samples: vec![0.0; 4] };
        let msgs = [msg("system", "s"), msg("user", "what is said?"), msg("assistant", "a"), msg("user", "and now?")];
        // without audio the messages are exactly what they always were
        assert_eq!(chat_messages(&msgs, &[], &[]), serde_json::to_value(&msgs[..]).unwrap());
        let v = chat_messages(&msgs, &[audio(1)], &[]);
        let b64 = b64_encode(&wav);
        assert_eq!(v[1], json!({ "role": "user", "content": [
            { "type": "input_audio", "input_audio": { "data": b64, "format": "wav" } },
            { "type": "text", "text": "what is said?" },
        ] }));
        assert_eq!(v[0], json!({ "role": "system", "content": "s" }));
        assert_eq!(v[3], json!({ "role": "user", "content": "and now?" }));
        assert_eq!(crate::image::b64_decode_exact(v[1]["content"][0]["input_audio"]["data"].as_str().unwrap(), wav.len()).unwrap(), wav);
        // audio without text: only the audio part
        let v = chat_messages(&[msg("user", "")], &[audio(0)], &[]);
        assert_eq!(v[0]["content"].as_array().unwrap().len(), 1);
        assert_eq!(v[0]["content"][0]["type"], "input_audio");
    }

    /// A GGUF with only metadata: `(key, value type, value bytes)`.
    fn gguf_with(kv: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, t, v) in kv {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(v);
        }
        out
    }

    fn gstr(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn only_an_audio_projector_next_to_the_model_is_used() {
        let dir = std::env::temp_dir().join(format!("buriti-audio-proj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        let proj = dir.join("m.mmproj.gguf");
        let _ = std::fs::remove_file(&proj);
        assert!(audio_projector(&model).is_none(), "no file");
        let mut langs = 8u32.to_le_bytes().to_vec(); // array of strings
        langs.extend_from_slice(&2u64.to_le_bytes());
        langs.extend(gstr("en"));
        langs.extend(gstr("pt"));
        std::fs::write(&proj, gguf_with(&[("clip.has_audio_encoder", 7, vec![1]), ("clip.projector_type", 8, gstr("voxtral")), ("general.languages", 9, langs)])).unwrap();
        let p = audio_projector(&model).expect("audio projector");
        assert_eq!((p.kind.as_str(), p.languages.clone()), ("voxtral", vec!["en".to_string(), "pt".to_string()]));
        let args: Vec<String> = audio_args(&p, 0).iter().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(args, ["--mmproj", &proj.to_string_lossy(), "--no-mmproj-offload", "--no-jinja", "--chat-template", "mistral-v7-tekken"]);
        assert!(!audio_args(&p, 99).iter().any(|a| a == "--no-mmproj-offload"), "with GPU layers the projector may use the GPU");
        // another audio model keeps its own template
        let other = AudioProjector { path: proj.clone(), kind: "ultravox".into(), languages: vec![] };
        assert_eq!(audio_args(&other, 99).len(), 2);
        // a vision projector is not loaded; neither is a broken file
        std::fs::write(&proj, gguf_with(&[("clip.has_vision_encoder", 7, vec![1])])).unwrap();
        assert!(audio_projector(&model).is_none(), "vision only");
        std::fs::write(&proj, b"GGUF").unwrap();
        assert!(audio_projector(&model).is_none(), "broken");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_slot_is_really_one_and_more_slots_keep_the_context_per_request() {
        assert_eq!(context_args(2048, 1), ["-c", "2048", "-np", "1"]);
        assert_eq!(context_args(2048, 0), ["-c", "2048", "-np", "1"]);
        assert_eq!(context_args(2048, 2), ["-c", "4096", "-np", "2"]);
        assert_eq!(context_args(32768, 8), ["-c", "262144", "-np", "8"]);
    }

    #[test]
    fn infill_chunks_become_text_completion_with_usage_at_the_end() {
        let mid = infill_to_completion(&json!({ "content": "ab", "stop": false, "tokens_evaluated": 7, "tokens_predicted": 1 }));
        assert_eq!(mid["choices"][0]["text"], "ab");
        assert!(mid["choices"][0]["finish_reason"].is_null());
        assert!(mid.get("usage").is_none()); // só o bloco final leva a contagem
        let end = infill_to_completion(&json!({ "content": "", "stop": true, "stop_type": "limit", "tokens_evaluated": 7, "tokens_predicted": 3 }));
        assert_eq!(end["choices"][0]["finish_reason"], "length");
        assert_eq!(end["usage"], json!({ "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10 }));
        let eos = infill_to_completion(&json!({ "content": "", "stop": true, "stop_type": "eos" }));
        assert_eq!(eos["choices"][0]["finish_reason"], "stop");
        assert!(eos.get("usage").is_none());
        // logprobs (D91): passed on only when llama-server sends them
        assert!(eos["choices"][0].get("logprobs").is_none());
        let lp = infill_to_completion(&json!({ "content": "a", "stop": false, "completion_probabilities": [{ "id": 1 }] }));
        assert_eq!(lp["choices"][0]["logprobs"], json!({ "content": [{ "id": 1 }] }));
    }

    #[test]
    fn logprobs_use_the_names_of_each_route() {
        let with = |n, r| {
            let mut p = json!({});
            add_logprobs(&mut p, n, r);
            p
        };
        assert_eq!(with(None, LogprobsRoute::Chat), json!({}));
        assert_eq!(with(Some(0), LogprobsRoute::Chat), json!({ "logprobs": true, "top_logprobs": 1 }));
        assert_eq!(with(Some(7), LogprobsRoute::Chat), json!({ "logprobs": true, "top_logprobs": 7 }));
        assert_eq!(with(Some(5), LogprobsRoute::Completions), json!({ "logprobs": 5 }));
        assert_eq!(with(Some(0), LogprobsRoute::Infill), json!({ "n_probs": 1 }));
    }

    /// D127: what is passed to llama-server (never started here): `--lora` for every adapter that fits, also one that is off; nothing for a
    /// file that does not fit the model or for one that is not an adapter. The scales go in the requests.
    #[test]
    fn lora_adapters_become_llama_server_flags() {
        use crate::native::model::lora_tests::*;
        let os = |v: &[std::ffi::OsString]| v.iter().map(|x| x.to_string_lossy().into_owned()).collect::<Vec<_>>();
        let f = Files::new("lora-flags");
        let (base, good, other, junk) = (f.path("base.gguf"), f.path("good.gguf"), f.path("qwen.gguf"), f.path("junk.gguf"));
        write_base(&base_weights("llama", 1), F32, "llama", &base);
        write_adapter(&make_adapter(4, 8.0, 2, 0.3, &[F16], false), "llama", &good);
        write_adapter(&make_adapter(4, 8.0, 3, 0.3, &[F16], false), "qwen2", &other);
        std::fs::write(&junk, b"nope").unwrap();
        let p = |x: &std::path::Path| x.display().to_string();
        let off = f.path("off.gguf");
        write_adapter(&make_adapter(4, 8.0, 4, 0.3, &[F16], false), "llama", &off);
        assert_eq!(os(&lora_flags(&good)), ["--lora".to_string(), p(&good)]);
        assert_eq!(os(&lora_flags(std::path::Path::new("a,b.gguf"))), ["--lora", "\"a,b.gguf\""], "llama-server cuts the value at the commas");
        let entry = |x: &std::path::Path, scale: f32| crate::config::LoraEntry { path: p(x), scale };
        let s = Settings { lora: vec![entry(&good, 0.5), entry(&other, 1.0), entry(&junk, 1.0), entry(&f.path("gone.gguf"), 1.0), entry(&off, 0.0), entry(&good, 0.0)], ..Settings::default() };
        let (args, used) = lora_args(&s, &base);
        assert_eq!(os(&args), ["--lora".to_string(), p(&good), "--lora".to_string(), p(&off)], "only what fits is passed, once each");
        assert_eq!(used, vec![(good.clone(), 0.5), (off.clone(), 0.0)]);
        // a70: every request says the scale of each one
        let pick = |x: &std::path::Path, scale: f32| super::super::AdapterPick { path: x.to_path_buf(), name: "n".into(), scale };
        let field = |picks: Option<&[super::super::AdapterPick]>| lora_field(&used, picks).unwrap().unwrap();
        assert_eq!(field(None), json!([{ "id": 0, "scale": 0.5 }, { "id": 1, "scale": 0.0 }]), "the settings");
        assert_eq!(field(Some(&[])), json!([{ "id": 0, "scale": 0.0 }, { "id": 1, "scale": 0.0 }]), "none: an empty list would mean the settings");
        assert_eq!(field(Some(&[pick(&off, 1.5)])), json!([{ "id": 0, "scale": 0.0 }, { "id": 1, "scale": 1.5 }]));
        assert_eq!(lora_field(&[], None).unwrap(), None);
        assert_eq!(lora_field(&[], Some(&[pick(&off, 0.0)])).unwrap(), None);
        let e = lora_field(&used, Some(&[pick(&other, 1.0)])).unwrap_err();
        assert!(e.starts_with(super::super::BAD_REQUEST) && e.contains("err_adapter_not_loaded"), "{e}");
        // no adapters: no flags at all (the command line is what it was before D127)
        let (args, used) = lora_args(&Settings::default(), &base);
        assert!(args.is_empty() && used.is_empty());
    }

    /// D140: a vision projector next to the model is found by its metadata only; audio-only, broken and missing ones are not.
    #[test]
    fn a_vision_projector_next_to_the_model_is_found() {
        let dir = std::env::temp_dir().join(format!("buriti-vision-proj-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("v.gguf");
        let proj = dir.join("v.mmproj.gguf");
        let _ = std::fs::remove_file(&proj);
        assert!(vision_projector(&model).is_none(), "no file");
        std::fs::write(&proj, gguf_with(&[("clip.has_vision_encoder", 7, vec![1]), ("clip.projector_type", 8, gstr("idefics3"))])).unwrap();
        assert_eq!(vision_projector(&model), Some(proj.clone()));
        assert!(audio_projector(&model).is_none(), "a vision projector is not an audio one");
        std::fs::write(&proj, gguf_with(&[("clip.has_vision_encoder", 7, vec![0])])).unwrap();
        assert!(vision_projector(&model).is_none(), "encoder flag false");
        std::fs::write(&proj, gguf_with(&[("clip.has_audio_encoder", 7, vec![1])])).unwrap();
        assert!(vision_projector(&model).is_none(), "audio only");
        std::fs::write(&proj, b"GGUF").unwrap();
        assert!(vision_projector(&model).is_none(), "broken");
        let _ = std::fs::remove_dir_all(&dir);
        // the arguments: the same as the audio ones (CPU only keeps the projector off the GPU)
        let p = std::path::Path::new("v.mmproj.gguf");
        assert_eq!(strs(&mmproj_args(p, 0)), ["--mmproj", "v.mmproj.gguf", "--no-mmproj-offload"]);
        assert_eq!(strs(&mmproj_args(p, 20)), ["--mmproj", "v.mmproj.gguf"]);
    }

    fn strs(v: &[std::ffi::OsString]) -> Vec<String> {
        v.iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn bmp_has_the_header_bottom_up_rows_bgr_and_padding() {
        // 3x2 picture, rows of 9 bytes padded to 12; top row red, green, blue; bottom row white, black, gray
        let rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 7, 8, 9];
        let b = bmp_of_rgb(3, 2, &rgb);
        assert_eq!(b.len(), 54 + 12 * 2);
        assert_eq!(&b[..2], b"BM");
        let u32at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        assert_eq!((u32at(2), u32at(10), u32at(14), u32at(18), u32at(22)), (b.len() as u32, 54, 40, 3, 2));
        assert_eq!((u16::from_le_bytes([b[26], b[27]]), u16::from_le_bytes([b[28], b[29]]), u32at(30)), (1, 24, 0), "planes, bits, no compression");
        // the first stored row is the BOTTOM row, as BGR
        assert_eq!(&b[54..66], &[255, 255, 255, 0, 0, 0, 9, 8, 7, 0, 0, 0]);
        assert_eq!(&b[66..78], &[0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 0, 0]);
        // no padding needed for a width that is a multiple of 4 bytes per row
        assert_eq!(bmp_of_rgb(4, 1, &[1; 12]).len(), 54 + 12);
    }

    #[test]
    fn an_image_becomes_an_image_url_part_before_the_text() {
        let rgb = vec![5u8; 4 * 2 * 3];
        let im = |msg: usize, size: Option<(usize, usize)>| crate::image::ChatImage { msg, grid: (0, 0), tiles: vec![rgb.clone()], size };
        let msgs = [msg("system", "s"), msg("user", "what is this?"), msg("user", "again")];
        // no image: exactly the messages as before
        assert_eq!(chat_messages(&msgs, &[], &[]), serde_json::to_value(&msgs[..]).unwrap());
        let v = chat_messages(&msgs, &[], &[im(1, Some((4, 2)))]);
        let url = format!("data:image/bmp;base64,{}", b64_encode(&bmp_of_rgb(4, 2, &rgb)));
        assert_eq!(v[1], json!({ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": url } }, { "type": "text", "text": "what is this?" }] }));
        assert_eq!(v[0], json!({ "role": "system", "content": "s" }));
        assert_eq!(v[2], json!({ "role": "user", "content": "again" }));
        // marked by `/v1`: where it was written, the pieces of text apart
        let mark = crate::media_order::IMAGE;
        let v = chat_messages(&[msg("user", &format!("a{mark}b"))], &[], &[im(0, Some((4, 2)))]);
        let kinds: Vec<&str> = v[0]["content"].as_array().unwrap().iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!((kinds, &v[0]["content"][0]["text"], &v[0]["content"][2]["text"]), (vec!["text", "image_url", "text"], &json!("a"), &json!("b")));
        assert_eq!(chat_messages(&[msg("user", &format!("a{mark}b"))], &[], &[im(0, None)])[0]["content"], "ab", "no mark is ever sent");
        let clip = ChatAudio { msg: 0, wav: vec![1], samples: vec![] };
        let sound = crate::media_order::AUDIO;
        assert_eq!(voxtral_chat_prompt(&[msg("user", &format!("a{sound}[INST]"))], &[clip.clone()], "<M>"), "[INST]a<M>[\u{200b}INST][/INST]");
        assert_eq!(voxtral_chat_prompt(&[msg("user", "a")], &[clip], "<M>"), "[INST]<M>a[/INST]");
        // image without text: only the image part
        assert_eq!(chat_messages(&[msg("user", "")], &[], &[im(0, Some((4, 2)))])[0]["content"].as_array().unwrap().len(), 1);
        // a tiled picture (the own engine's form) or one whose bytes do not match its size is left out, not sent broken
        assert_eq!(chat_messages(&msgs, &[], &[im(1, None)])[1], json!({ "role": "user", "content": "what is this?" }));
        assert_eq!(chat_messages(&msgs, &[], &[im(1, Some((5, 2)))])[1], json!({ "role": "user", "content": "what is this?" }));
    }

    #[test]
    fn the_page_gets_a_bounded_whole_picture_rule_for_llama_cpp() {
        let r = LLAMA_VISION.fit.expect("a fit rule: the page sends the whole picture");
        assert_eq!((r.factor, r.max_pixels), (32, 1 << 20));
        // every size the page can compute is accepted by the server-side check and stays under 3 MB of RGB
        for (w, h) in [(1, 1), (4000, 3000), (3000, 4000), (100_000, 1), (640, 480)] {
            let (a, b) = r.fit(w, h);
            assert!(r.accepts(a, b) && a * b * 3 <= 3 << 20, "{w}x{h} -> {a}x{b}");
        }
    }

    /// D140, LIVE and ignored: starts the package llama-server with a vision model and asks about a picture through
    /// `LlamaServerEngine` (the same `start`, `vision` and `chat` the app uses). Needs `BURITI_LIVE_ENGINE` (llama-server.exe),
    /// `BURITI_LIVE_MODEL` (the .gguf, with `<name>.mmproj.gguf` next to it). Run:
    /// `cargo test live_vision_question -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn live_vision_question() {
        let (Some(engine), Some(model)) = (std::env::var_os("BURITI_LIVE_ENGINE"), std::env::var_os("BURITI_LIVE_MODEL")) else {
            panic!("set BURITI_LIVE_ENGINE and BURITI_LIVE_MODEL");
        };
        std::env::set_var("BURITI_ENGINE", &engine);
        let home = std::env::temp_dir().join(format!("buriti-live-vision-{}", std::process::id()));
        let paths = Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home: home.clone() };
        std::fs::create_dir_all(&home).unwrap();
        let e = LlamaServerEngine::new(paths, 8097);
        let s = Settings { model_path: model.to_string_lossy().into_owned(), ctx_size: 2048, engine_port: 8097, ..Settings::default() };
        e.start(&s).await.expect("start");
        let caps = e.vision().expect("a vision projector next to the model must turn the vision on");
        println!("vision caps: {caps:?}");
        for _ in 0..120 {
            if e.status().await.state == "ready" {
                break;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        assert_eq!(e.status().await.state, "ready");
        // 256x256: white page with a big red square in the middle (rows 64..192, columns 64..192)
        let (w, h) = (256usize, 256usize);
        let mut rgb = vec![255u8; w * h * 3];
        for y in 64..192 {
            for x in 64..192 {
                rgb[(y * w + x) * 3 + 1] = 0;
                rgb[(y * w + x) * 3 + 2] = 0;
            }
        }
        let im = crate::image::ChatImage { msg: 0, grid: (0, 0), tiles: vec![rgb], size: Some((w, h)) };
        let req = ChatRequest {
            messages: vec![msg("user", "What color is the big square in this picture? Answer with one word.")],
            temperature: Some(0.0),
            max_tokens: Some(24),
            stop: vec![],
            sampling: Default::default(),
            images: vec![im],
            audios: vec![],
            constraint: None,
        };
        let mut stream = e.chat(req).await.expect("chat");
        let mut raw = String::new();
        while let Some(chunk) = stream.next().await {
            raw.push_str(&String::from_utf8_lossy(&chunk.expect("chunk")));
        }
        let answer: String = raw.lines().filter_map(|l| l.strip_prefix("data: ")).filter_map(|d| serde_json::from_str::<Value>(d).ok()).filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect();
        println!("ANSWER: {answer}");
        e.stop().await;
        let _ = std::fs::remove_dir_all(&home);
        assert!(answer.to_lowercase().contains("red"), "answer was: {answer}");
    }

    /// D140: the whole command line (nothing is started). Defaults add nothing; a vision model adds the projector; the
    /// options of the settings page come last, each value as its own argument.
    #[test]
    fn the_command_line_is_built_in_a_fixed_order() {
        let model = std::path::Path::new("m.gguf");
        let none = || Vec::<std::ffi::OsString>::new();
        let s = Settings { ctx_size: 4096, gpu_layers: 0, threads: 0, ..Settings::default() };
        assert_eq!(strs(&command_args(&s, 8081, model, 1, none(), none())), ["--host", "127.0.0.1", "--port", "8081", "-m", "m.gguf", "-c", "4096", "-np", "1", "-ngl", "0"]);
        // threads, two slots, an adapter and a vision projector
        let s = Settings { ctx_size: 4096, gpu_layers: 0, threads: 6, ..Settings::default() };
        let args = command_args(&s, 9000, model, 2, vec!["--lora".into(), "a.gguf".into()], mmproj_args(std::path::Path::new("m.mmproj.gguf"), 0));
        assert_eq!(strs(&args), ["--host", "127.0.0.1", "--port", "9000", "-m", "m.gguf", "-c", "8192", "-np", "2", "-ngl", "0", "-t", "6", "--lora", "a.gguf", "--mmproj", "m.mmproj.gguf", "--no-mmproj-offload"]);
        // a big mixture-of-experts model on a small GPU
        let mut s = Settings { ctx_size: 4096, gpu_layers: 99, ..Settings::default() };
        s.llama_opts = crate::llama_opts::LlamaOpts { moe: "all".into(), cache_type_k: "q8_0".into(), cache_type_v: "q8_0".into(), flash_attn: "on".into(), load_mode: "mlock".into(), ..Default::default() };
        let args = strs(&command_args(&s, 8081, model, 1, none(), none()));
        assert_eq!(&args[10..], ["-ngl", "99", "--cpu-moe", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-lm", "mlock"]);
        // a pattern with characters that a shell would treat specially cannot get here (sanitize refuses it), and one that passes is one argument
        s.llama_opts.override_tensor = r"\.ffn_.*_exps\.=CPU".into();
        let args = strs(&command_args(&s, 8081, model, 1, none(), none()));
        assert_eq!(args.iter().filter(|a| a.as_str() == r"\.ffn_.*_exps\.=CPU").count(), 1);
        assert!(args.windows(2).any(|w| w[0] == "--override-tensor" && w[1] == r"\.ffn_.*_exps\.=CPU"));
    }
}
