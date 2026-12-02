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

/// Motor da fase 1: gerencia um processo `llama-server` (llama.cpp) em 127.0.0.1.
pub struct LlamaServerEngine {
    paths: Paths,
    child: Mutex<Option<Child>>,
    last_error: Mutex<Option<String>>,
    port: AtomicU16,
    /// what the running llama-server does with audio (set when it is started with an audio mmproj)
    audio: std::sync::Mutex<Option<AudioCaps>>,
    /// the audio projector is Voxtral's: audio goes through a raw prompt, not the chat route (D102)
    voxtral: std::sync::atomic::AtomicBool,
    /// cliente com timeout curto (health check)
    http: reqwest::Client,
    /// cliente sem timeout total (streaming do chat)
    stream_http: reqwest::Client,
}

impl LlamaServerEngine {
    pub fn new(paths: Paths, port: u16) -> Self {
        Self {
            paths,
            child: Mutex::new(None),
            last_error: Mutex::new(None),
            port: AtomicU16::new(port),
            audio: std::sync::Mutex::new(None),
            voxtral: std::sync::atomic::AtomicBool::new(false),
            http: reqwest::Client::builder().timeout(Duration::from_millis(800)).build().expect("cliente http"),
            stream_http: reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).build().expect("cliente http"),
        }
    }

    fn port(&self) -> u16 {
        self.port.load(Ordering::Relaxed)
    }

    fn set_audio(&self, caps: Option<AudioCaps>) {
        *self.audio.lock().unwrap_or_else(|e| e.into_inner()) = caps;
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

    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.stop().await;
        *self.last_error.lock().await = None;

        let bin = self.paths.engine_binary();
        if !bin.is_file() {
            return Err(crate::errcode::coded("err_engine_missing", &[&bin.display().to_string()], format!("Engine not found: {}", bin.display())));
        }
        let model = s.model_file(&self.paths)?;

        let log_path = self.paths.home.join("engine.log");
        let log = std::fs::File::create(&log_path).map_err(|e| format!("engine.log: {e}"))?;
        let log_err = log.try_clone().map_err(|e| format!("engine.log: {e}"))?;

        // porta interna: se a configurada estiver ocupada, usa outra livre (só este programa a usa)
        let engine_port = crate::config::free_local_port(s.engine_port);
        if engine_port != s.engine_port {
            eprintln!("[llama] porta {} ocupada; o llama-server usa a {engine_port}", s.engine_port);
        }
        let mut cmd = Command::new(&bin);
        // requests at the same time (D92): same plan as the own engine, before the model takes its share of the RAM
        let slots = self.slots_plan(s, &model).await;
        cmd.arg("--host").arg("127.0.0.1")
            .arg("--port").arg(engine_port.to_string())
            .arg("-m").arg(&model)
            .args(context_args(s.ctx_size, slots.as_ref().map_or(1, |p| p.plan.slots)))
            .arg("-ngl").arg(s.gpu_layers.to_string());
        if s.threads > 0 {
            cmd.arg("-t").arg(s.threads.to_string());
        }
        // LoRA adapters (D127): passed to llama-server; the ones that do not fit this model are left out (the card says why)
        let (lora_flags, lora_applied) = {
            let (s2, m2) = (s.clone(), model.clone());
            tokio::task::spawn_blocking(move || lora_args(&s2, &m2)).await.unwrap_or_default()
        };
        cmd.args(lora_flags);
        // audio models (D99): the projector next to the model, and for Voxtral our choice of chat template
        let projector = audio_projector(&model);
        if let Some(p) = &projector {
            cmd.args(audio_args(p, s.gpu_layers));
        }
        if let Some(dir) = bin.parent() {
            if !dir.as_os_str().is_empty() {
                cmd.current_dir(dir); // DLLs/libs ao lado do binário
            }
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::from(log))
            .stderr(Stdio::from(log_err))
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        crate::child_guard::before_spawn(&mut cmd);
        let child = cmd.spawn().map_err(|e| crate::errcode::coded("err_engine_start", &[&e.to_string()], format!("Failed to start the engine: {e}")))?;
        crate::child_guard::after_spawn(&child);
        self.port.store(engine_port, Ordering::Relaxed);
        *self.child.lock().await = Some(child);
        self.voxtral.store(projector.as_ref().is_some_and(|p| p.kind == "voxtral"), Ordering::SeqCst);
        self.set_audio(projector.map(|p| AudioCaps { chunk_seconds: crate::audio::CHUNK_SECONDS, tokens_per_chunk: crate::audio::TOKENS_PER_CHUNK, languages: p.languages }));
        crate::parallel::set_live(slots);
        crate::native::lora::set_live(if lora_applied.is_empty() { None } else { Some(crate::native::lora::Live { engine: "llama", applied: lora_applied }) });
        Ok(())
    }

    fn audio(&self) -> Option<AudioCaps> {
        self.audio.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    async fn stop(&self) {
        self.set_audio(None);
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
                let m = crate::errcode::coded("err_engine_exit", &[&code.to_string()], format!("The engine exited ({code}). See engine.log"));
                *self.last_error.lock().await = Some(m.clone());
                EngineStatus { state: "error", message: Some(m) }
            }
            Some(Err(e)) => EngineStatus { state: "error", message: Some(e.to_string()) },
            Some(Ok(None)) => {
                let url = format!("http://127.0.0.1:{}/health", self.port());
                let ok = matches!(self.http.get(url).send().await, Ok(r) if r.status().is_success());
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
        let mut payload = json!({ "messages": chat_messages(&req.messages, &req.audios), "stream": true, "stream_options": { "include_usage": true } });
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
                add_logprobs(&mut payload, req.sampling.logprobs, LogprobsRoute::Completions);
                self.post_stream("/v1/completions", payload).await
            }
        }
    }
}

impl LlamaServerEngine {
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
                model_bytes: std::fs::metadata(&model).map(|m| m.len()).unwrap_or(0),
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
        let v: Value = self.stream_http.get(url).send().await.map_err(|e| e.to_string())?.json().await.map_err(|e| e.to_string())?;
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
        let resp = self.stream_http.post(url).json(&payload).send().await.map_err(|e| e.to_string())?;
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

/// Reads the projector's metadata (never anything else of it). `None` for no file, an unreadable one or a vision-only one:
/// images are not sent to llama.cpp, so a vision projector is not loaded.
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

/// Extra llama-server arguments of an audio model.
fn audio_args(p: &AudioProjector, gpu_layers: u32) -> Vec<std::ffi::OsString> {
    let mut a: Vec<std::ffi::OsString> = vec!["--mmproj".into(), p.path.clone().into_os_string()];
    // llama-server puts the projector on a GPU by default even with `-ngl 0`: respect a CPU-only setting
    if gpu_layers == 0 {
        a.push("--no-mmproj-offload".into());
    }
    // The template inside the Voxtral GGUF (ggml-org) starts every chat without a system message with a long system prompt
    // of another model (a coding agent). Use llama.cpp's built-in Mistral format instead: `[INST]..[/INST]`, and
    // `[SYSTEM_PROMPT]` only when the request has a system message.
    if p.kind == "voxtral" {
        a.extend(["--no-jinja", "--chat-template", "mistral-v7-tekken"].map(Into::into));
    }
    a
}

/// The `messages` of the request to llama-server: text as always; a message with audio becomes a list of content parts,
/// the audio first (the order Voxtral is trained with), as `input_audio` with the WAV in base64.
fn chat_messages(messages: &[super::ChatMsg], audios: &[ChatAudio]) -> Value {
    messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut parts: Vec<Value> = audios.iter().filter(|a| a.msg == i).map(|a| json!({ "type": "input_audio", "input_audio": { "data": b64_encode(&a.wav), "format": "wav" } })).collect();
            if parts.is_empty() {
                return json!({ "role": m.role, "content": m.content });
            }
            if !m.content.is_empty() {
                parts.push(json!({ "type": "text", "text": m.content }));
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

/// Voxtral's chat format (Mistral "tekken"), with the audio right before the text of its message and nothing in between:
/// a line break there makes the model refuse to answer (D102). llama-server adds the BOS.
fn voxtral_chat_prompt(messages: &[super::ChatMsg], audios: &[ChatAudio], marker: &str) -> String {
    let mut out = String::new();
    for (i, m) in messages.iter().enumerate() {
        let text = defuse(&m.content, marker);
        match m.role.as_str() {
            "system" => out.push_str(&format!("[SYSTEM_PROMPT]{text}[/SYSTEM_PROMPT]")),
            "assistant" => out.push_str(&format!("{text}</s>")),
            _ => {
                let marks = marker.repeat(audios.iter().filter(|a| a.msg == i).count());
                out.push_str(&format!("[INST]{marks}{text}[/INST]"));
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

/// `--lora <file>` (or `--lora-scaled <file> <scale>` when the scale is not 1) for one adapter (D127).
fn lora_flags(path: &std::path::Path, scale: f32) -> Vec<std::ffi::OsString> {
    if (scale - 1.0).abs() < 1e-6 {
        vec!["--lora".into(), path.as_os_str().to_owned()]
    } else {
        vec!["--lora-scaled".into(), path.as_os_str().to_owned(), format!("{scale}").into()]
    }
}

/// The llama-server arguments for the adapters of the settings, and the paths used. An adapter with scale 0, or one whose
/// header does not fit the model (not an adapter, another architecture, a tensor the model lacks), is left out.
fn lora_args(s: &Settings, model: &std::path::Path) -> (Vec<std::ffi::OsString>, Vec<String>) {
    use crate::native::lora;
    let base = lora::open_base(model).ok();
    let (mut args, mut used) = (Vec::new(), Vec::new());
    for e in s.lora.iter().filter(|e| e.scale > 0.0) {
        let p = std::path::Path::new(&e.path);
        let checked = match &base {
            Some(b) => lora::inspect_against(p, b, false),
            None => lora::inspect(p),
        };
        match checked {
            Ok(_) => {
                args.extend(lora_flags(p, e.scale));
                used.push(e.path.clone());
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
        assert_eq!(chat_messages(&msgs, &[]), serde_json::to_value(&msgs[..]).unwrap());
        let v = chat_messages(&msgs, &[audio(1)]);
        let b64 = b64_encode(&wav);
        assert_eq!(v[1], json!({ "role": "user", "content": [
            { "type": "input_audio", "input_audio": { "data": b64, "format": "wav" } },
            { "type": "text", "text": "what is said?" },
        ] }));
        assert_eq!(v[0], json!({ "role": "system", "content": "s" }));
        assert_eq!(v[3], json!({ "role": "user", "content": "and now?" }));
        assert_eq!(crate::image::b64_decode_exact(v[1]["content"][0]["input_audio"]["data"].as_str().unwrap(), wav.len()).unwrap(), wav);
        // audio without text: only the audio part
        let v = chat_messages(&[msg("user", "")], &[audio(0)]);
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

    /// D127: what is passed to llama-server (never started here): `--lora` for scale 1, `--lora-scaled` otherwise, nothing for
    /// scale 0, for a file that does not fit the model or for one that is not an adapter.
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
        assert_eq!(os(&lora_flags(&good, 1.0)), ["--lora".to_string(), p(&good)]);
        assert_eq!(os(&lora_flags(&good, 0.5)), ["--lora-scaled".to_string(), p(&good), "0.5".to_string()]);
        assert_eq!(os(&lora_flags(&good, 1.75)), ["--lora-scaled".to_string(), p(&good), "1.75".to_string()]);
        let entry = |x: &std::path::Path, scale: f32| crate::config::LoraEntry { path: p(x), scale };
        let s = Settings { lora: vec![entry(&good, 0.5), entry(&other, 1.0), entry(&junk, 1.0), entry(&f.path("gone.gguf"), 1.0), entry(&good, 0.0)], ..Settings::default() };
        let (args, used) = lora_args(&s, &base);
        assert_eq!(os(&args), ["--lora-scaled".to_string(), p(&good), "0.5".to_string()], "only the adapter that fits is passed; scale 0 is left out");
        assert_eq!(used, vec![p(&good)]);
        // no adapters: no flags at all (the command line is what it was before D127)
        let (args, used) = lora_args(&Settings::default(), &base);
        assert!(args.is_empty() && used.is_empty());
    }
}
