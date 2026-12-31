use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Writes a secret (a key, a password) so that nobody else on the machine can read it, on Unix: a folder that THIS call creates
/// is made `0700` (a folder that already exists, such as a home folder, is left as it is), and the file is created with `0600`
/// from the start (no window with the default mode); an existing file is tightened too. On Windows the file (and a
/// folder this call creates) gets an owner-only access list, whatever the folder above allows (`winacl.rs`).
pub fn write_private(file: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
        let existed = dir.exists();
        std::fs::create_dir_all(dir)?;
        #[cfg(unix)]
        if !existed {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        }
        #[cfg(not(unix))]
        if !existed {
            let _ = crate::winacl::owner_only(dir);
        }
    }
    // Atomic: a temp file in the same folder (0600 from the start on Unix) renamed over the target, so another instance
    // that reads the key while it is being replaced never sees a half-written one. The renamed file keeps the 0600 mode.
    // On Windows the file gets an access list of its own (`winacl.rs`).
    crate::fsafe::write_atomic_secret(file, data)
}

/// Configurações editáveis pela interface web.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Nome do arquivo .gguf dentro da pasta de modelos ("" = nenhum).
    pub model: String,
    /// Caminho absoluto de um .gguf em qualquer lugar do disco ("" = usar `model`).
    /// O arquivo é usado onde está: nunca é enviado nem copiado.
    pub model_path: String,
    /// Camadas descarregadas na GPU. 0 = só CPU/RAM.
    pub gpu_layers: u32,
    /// Threads de CPU. 0 = automático.
    pub threads: u32,
    /// Tamanho do contexto em tokens.
    pub ctx_size: u32,
    /// Kept only so the settings file keeps loading: llama-server now starts on a RANDOM free loopback port for every start, with its own
    /// `--api-key` (NET-02 / SUP-01); this number is no longer the port that is used.
    pub engine_port: u16,
    /// Qual motor usar: "llama" (llama.cpp baixado) ou "native" (motor próprio do Buriti).
    pub engine_kind: String,
    /// Motor próprio: onde calcular. "auto" (a GPU dedicada, se o modelo couber nela), "cpu" ou "gpu" (D69).
    pub processor: String,
    /// Motor próprio: qual adaptador de GPU usar. "best" = o melhor; ou o nome, o índice ou "backend:vulkan" como em `buriti --gpu-info`.
    pub gpu_device: String,
    /// Own engine: how many of the first layers go to the GPU when the model is divided with the CPU (a68). 0 = automatic: all of them when they fit,
    /// otherwise as many as fit. Not `gpu_layers`, which is the `-ngl` of llama.cpp and where 0 means none.
    pub native_gpu_layers: u32,
    /// Modelo dedicado de autocompletar (FIM, D78): nome de um .gguf da pasta models ("" = nenhum). Só no motor próprio.
    pub fim_model: String,
    /// Como `model_path`, para o modelo FIM: caminho absoluto de um .gguf em qualquer lugar ("" = usar `fim_model`).
    pub fim_model_path: String,
    /// "auto" (padrão: o plano de memória decide entre compartilhado, residente e sob demanda) ou "off" (um modelo só).
    pub fim_mode: String,
    /// Unload the model after some time without requests (D85): "auto" (the machine decides), "never" or minutes.
    pub idle_unload: String,
    /// Per-model override of `idle_unload` (D146): the model id as `/v1/models` names it (file name, or `mlx/<id>`) to
    /// `"never"` or a number of minutes (1 to 1440). A model that is not listed uses `idle_unload`.
    pub idle_models: std::collections::BTreeMap<String, String>,
    /// Requests that run at the same time (D92): "auto" (the memory plan decides) or 1 to 8. 1 = one at a time.
    pub parallel: String,
    /// Detail of the audio the model receives (D114): "auto", "normal" (187 tokens per 30 s, as llama.cpp) or "high" (375).
    /// Own engine only.
    pub audio_detail: String,
    /// Own engine, speculative decoding without a second model (prompt lookup): "auto" (on where the output is provably identical
    /// to normal decoding) or "off".
    pub speculative: String,
    /// Own engine, speculative decoding WITH a second model (draft model): absolute path of a small `.gguf` of the same vocabulary as the
    /// chat model ("" = off). The output stays identical to normal decoding; see `native/draft.rs`.
    pub draft_model: String,
    /// Who transcribes `/v1/audio/transcriptions` (D122): "auto" (as before: the loaded audio model), "voxtral" (the same,
    /// said explicitly), "whisper" (whisper.cpp, its own package and model) "cohere" (Cohere Transcribe 2 Nano, its own
    /// model, experimental), "qwen3-asr-0.6b" or "qwen3-asr-1.7b" (Qwen3-ASR, its own model, experimental).
    pub transcribe_engine: String,
    /// Id of the Whisper model (`whisper::models`); "" = the first one installed.
    pub whisper_model: String,
    /// Who runs the Whisper model (ROADMAP item 34): "auto" (the built-in engine when the model file loads, the whisper-server only
    /// as a fallback when it is already installed), "native" (always built-in: no package, no child process) or "server".
    pub whisper_engine: String,
    /// Skip the silent parts before the built-in Whisper hears the audio (`crate::vad`, ROADMAP item 93). Off by default; the form field
    /// `vad_filter` of a request wins. The whisper-server never uses it.
    pub whisper_vad: bool,
    /// Cohere Transcribe (`transcribe_engine` = "cohere"): leave out fillers and repetitions. Off = every word as it was said.
    pub cohere_clean: bool,
    /// TinyASR (`transcribe_engine` = "tinyasr"): the language of the audio when a request names none ("en", "es", "it" or "pt"). The
    /// model does not detect it; "" = every request must name it.
    pub tinyasr_language: String,
    /// Read answers aloud (0.9.1): the voice model, the voice and the speed of the speaker button under an answer. "" = the smallest installed
    /// voice model (Nano, then Pico, then Mini) and its first voice. The ids are those of `audiogen_catalog` (letters, digits, `.`, `-`, `_`).
    pub speak_model: String,
    pub speak_voice: String,
    /// 0.5 to 2.0 (anything else becomes 1.0).
    pub speak_speed: f32,
    /// Optional guard for the chat (A55-GUARD): the file name of an INSTALLED chat model that reads the question and the answer and says SAFE or
    /// UNSAFE; "" = off (the default). A plain name, never a path.
    pub guard_model: String,
    /// CUDA package of llama.cpp (D133): which CUDA version to download, "auto" (the machine decides), "12" or "13".
    pub cuda_version: String,
    /// LoRA adapters (D127), applied in order on top of the model: the path of each `.gguf` file (used where it is, never
    /// copied) and a scale from 0 to 2. Own engine (CPU only) and llama.cpp (`--lora`).
    pub lora: Vec<LoraEntry>,
    /// llama.cpp options for models bigger than the video memory (D140): experts in RAM, KV cache type, flash attention, load mode.
    pub llama_opts: crate::llama_opts::LlamaOpts,
    /// Own engine, CPU: how the KV cache is stored. "f16" (default, exact as always), "q8_0" (8-bit blocks, about half the
    /// memory, a small approximation) or "q4_0" (4-bit blocks, 28% of the memory, experimental). A model that cannot use it (head size not a multiple of 32, Qwen3.5, gpt-oss) stays on f16.
    pub kv_type: String,
    /// Own engine, dense models larger than the free memory (P12, a56): "0" = off (default), "N" = keep the first N layers pinned and stream the rest
    /// from the mapped file, "auto" = the free RAM decides. Streamed layers are read with the plain kernels (not repacked). See `native/layer_stream.rs`.
    pub stream_layers: String,
    /// What happens when the conversation does not fit in the context (D234): "window" (default: the oldest whole turns are left
    /// out), "middle" (the first turn and the newest ones stay) or "stop" (nothing is left out; the request is refused).
    pub context_overflow: String,
    /// gpt-oss only (A21, Harmony `Reasoning: low|medium|high` line of the system message): how much the model reasons before it answers.
    /// "medium" (default, what the template writes when nothing is given). A request can override it (`reasoning_effort`); other models ignore it.
    pub reasoning_effort: String,
    /// Start with the system (ROADMAP 22): the program registers itself to start at login with `--background`. OFF by default; the
    /// real switch is the system entry (`autostart.rs`), this is the record of what the owner asked for.
    pub autostart: bool,
    /// The language of the web interface (a code of `tray_texts`), recorded by the page when the user changes it: the tray menu is native
    /// and cannot read the browser's choice. Empty = unknown (the tray then follows the system language). Owned by `/api/ui-lang`.
    pub ui_lang: String,
    /// Chat models that may stay in memory at once (1 to 4; 1 = one, the default). Above 1, a `/v1` or Ollama request that names
    /// another installed model loads it next to the current one when the memory plan allows (`residency.rs`, `resident.rs`).
    pub resident_models: u32,
    /// Keep the state of each web conversation on disk, encrypted, so that reopening a long chat answers quickly (`convstate.rs`,
    /// own engine on the CPU). Off by default: it writes a large file after every answer.
    pub conv_state: bool,
    /// Most disk space the saved states may take together, in MiB; the least recently used are removed first.
    pub conv_state_max_mb: u32,
    /// How the own engine writes the chat prompt: "auto" (the hand-written format of the model, as always) or "generic" (the Jinja template of
    /// the file, `native/chat_generic.rs`). Not on the Settings page: a named model (`named_models.rs`) may set it. The llama.cpp engine ignores it.
    pub chat_template: String,
    /// Keep a local history of the runs (model, machine, speed; never the content) in `logs/` of the data folder (`runlog.rs`). OFF by default.
    pub run_log: bool,
    /// Give the chat of the page the facts the person saved about themselves (`remember/`). OFF by default; changed only by `/api/remember/enable`.
    pub remember: bool,
    /// While a model works, write one line of readings of the computer every few seconds in `health/` of the data folder, so that the last ones are
    /// known if the computer stops (`health/recorder.rs`; never the content). Changed only by `/api/health/recorder`.
    pub health_recorder: bool,
    /// Half of the threads and short rests (`health/gentle.rs`). OFF by default; changed only by `/api/health/gentle`.
    pub gentle: bool,
    /// Days that a file sent to `/v1/files` is kept when the request does not say (1 to 90; `v1_files.rs`). Only for files sent after the change.
    pub api_file_days: u32,
}

/// One LoRA adapter of the settings.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LoraEntry {
    pub path: String,
    pub scale: f32,
}

impl Default for LoraEntry {
    fn default() -> Self {
        Self { path: String::new(), scale: 1.0 }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: String::new(),
            model_path: String::new(),
            gpu_layers: 0,
            threads: 0,
            ctx_size: 2048,
            engine_port: 8081,
            // the own engine is the main one and starts selected (D193); llama.cpp is the alternative the user can pick
            engine_kind: "native".into(),
            processor: "auto".into(),
            gpu_device: "best".into(),
            native_gpu_layers: 0,
            fim_model: String::new(),
            fim_model_path: String::new(),
            fim_mode: "auto".into(),
            idle_unload: "auto".into(),
            idle_models: Default::default(),
            parallel: "auto".into(),
            audio_detail: "auto".into(),
            speculative: "auto".into(),
            draft_model: String::new(),
            transcribe_engine: "auto".into(),
            whisper_model: String::new(),
            whisper_engine: "auto".into(),
            whisper_vad: false,
            cohere_clean: false,
            tinyasr_language: String::new(),
            speak_model: String::new(),
            speak_voice: String::new(),
            speak_speed: 1.0,
            guard_model: String::new(),
            cuda_version: "auto".into(),
            lora: Vec::new(),
            llama_opts: Default::default(),
            kv_type: "f16".into(),
            stream_layers: "0".into(),
            context_overflow: "window".into(),
            reasoning_effort: "medium".into(),
            autostart: crate::autostart::plant(6),
            ui_lang: String::new(),
            resident_models: 1,
            conv_state: true,
            conv_state_max_mb: 2048,
            chat_template: "auto".into(),
            run_log: false,
            remember: false,
            health_recorder: crate::health::recorder::ON_BY_DEFAULT,
            gentle: false,
            api_file_days: crate::v1_files::DEFAULT_KEEP_DAYS,
        }
    }
}

impl Settings {
    /// Valida e normaliza valores vindos da web (nunca confiar no cliente).
    pub fn sanitize(mut self) -> Result<Self, String> {
        if !self.model.is_empty() && !valid_model_name(&self.model) {
            return Err(crate::errcode::coded("err_model_name", &[], "Invalid model name (use a .gguf file from the models folder)."));
        }
        self.model_path = self.model_path.trim().trim_matches('"').to_string();
        if !self.model_path.is_empty() {
            let p = Path::new(&self.model_path);
            crate::fsafe::local_abs_path(p)?; // NET-07: no UNC path
            if self.model_path.contains('\0')
                || !p.is_absolute()
                || !(self.model_path.to_ascii_lowercase().ends_with(".gguf") || crate::hfmodel::folder::is_hf_dir(p))
            {
                return Err(crate::errcode::coded("err_model_path", &[], "Invalid path: use the full path of a .gguf file."));
            }
        }
        self.gpu_layers = self.gpu_layers.min(999);
        self.native_gpu_layers = self.native_gpu_layers.min(999);
        self.resident_models = crate::residency::clamp_max(self.resident_models as usize) as u32;
        self.conv_state_max_mb = if self.conv_state_max_mb == 0 { 2048 } else { self.conv_state_max_mb.clamp(128, 65536) };
        self.api_file_days = crate::v1_files::clamp_days(self.api_file_days); // the page gets an error instead (`put_settings`)
        if !["auto", "generic"].contains(&self.chat_template.as_str()) {
            self.chat_template = "auto".into();
        }
        self.threads = self.threads.min(256);
        self.ctx_size = self.ctx_size.clamp(256, 32768);
        if self.engine_port < 1024 {
            return Err(crate::errcode::coded("err_port_min", &[], "The engine port must be >= 1024."));
        }
        if self.engine_kind != "llama" && self.engine_kind != "native" {
            return Err(crate::errcode::coded("err_engine_kind", &[], "Invalid engine (use \"llama\" or \"native\")."));
        }
        // processador e dispositivo (D69): valores desconhecidos viram o padrão em vez de erro (a interface só oferece os válidos)
        self.processor = self.processor.trim().to_ascii_lowercase();
        if !["auto", "cpu", "gpu"].contains(&self.processor.as_str()) {
            self.processor = "auto".into();
        }
        self.gpu_device = self.gpu_device.chars().filter(|c| !c.is_control()).collect::<String>().trim().chars().take(100).collect();
        if self.gpu_device.is_empty() {
            self.gpu_device = "best".into();
        }
        // modelo FIM (D78): validado como o modelo do chat
        if !self.fim_model.is_empty() && !valid_model_name(&self.fim_model) {
            return Err(crate::errcode::coded("err_fim_name", &[], "Invalid autocomplete model name (use a .gguf file from the models folder)."));
        }
        self.fim_model_path = self.fim_model_path.trim().trim_matches('"').to_string();
        if !self.fim_model_path.is_empty() {
            let p = Path::new(&self.fim_model_path);
            crate::fsafe::local_abs_path(p)?; // NET-07
            if self.fim_model_path.contains('\0') || !p.is_absolute() || !self.fim_model_path.to_ascii_lowercase().ends_with(".gguf") {
                return Err(crate::errcode::coded("err_fim_path", &[], "Invalid autocomplete model path: use the full path of a .gguf file."));
            }
        }
        self.fim_mode = self.fim_mode.trim().to_ascii_lowercase();
        if self.fim_mode != "auto" && self.fim_mode != "off" {
            self.fim_mode = "auto".into();
        }
        // idle unload (D85): unknown values fall back to the automatic mode
        self.idle_unload = self.idle_unload.trim().to_ascii_lowercase();
        if !matches!(self.idle_unload.as_str(), "never" | "now") && !self.idle_unload.parse::<u32>().is_ok_and(|m| (1..=1440).contains(&m)) {
            self.idle_unload = "auto".into();
        }
        self.idle_models = sanitize_idle_models(std::mem::take(&mut self.idle_models))?; // D146
        self.parallel = crate::parallel::normalize_setting(&self.parallel); // D92
        self.audio_detail = self.audio_detail.trim().to_ascii_lowercase();
        if self.audio_detail != "normal" && self.audio_detail != "high" {
            self.audio_detail = "auto".into();
        }
        self.speculative = self.speculative.trim().to_ascii_lowercase();
        if self.speculative != "off" {
            self.speculative = "auto".into();
        }
        // draft model of speculative decoding: validated like the model path (absolute, `.gguf`, no NUL); the GGUF header is checked at start
        self.draft_model = self.draft_model.trim().trim_matches('"').to_string();
        if !self.draft_model.is_empty() {
            crate::fsafe::local_abs_path(Path::new(&self.draft_model))?; // NET-07
        }
        if !self.draft_model.is_empty() && (self.draft_model.contains('\0') || !Path::new(&self.draft_model).is_absolute() || !self.draft_model.to_ascii_lowercase().ends_with(".gguf")) {
            return Err(crate::errcode::coded("err_draft_path", &[], "Invalid draft model path: use the full path of a .gguf file."));
        }
        // transcription engine and Whisper model (D122): unknown values fall back to the default, never to an error
        self.transcribe_engine = self.transcribe_engine.trim().to_ascii_lowercase();
        if !["voxtral", "whisper", crate::whisper::cohere::ENGINE, crate::whisper::tinyasr::ENGINE].contains(&self.transcribe_engine.as_str()) && crate::whisper::qwen_asr::find(&self.transcribe_engine).is_none() {
            self.transcribe_engine = "auto".into();
        }
        self.tinyasr_language = self.tinyasr_language.trim().to_ascii_lowercase();
        if !crate::native::tinyasr::is_language(&self.tinyasr_language) {
            self.tinyasr_language = String::new();
        }
        self.whisper_model = self.whisper_model.trim().to_ascii_lowercase();
        if !crate::whisper::models::valid_id(&self.whisper_model) {
            self.whisper_model.clear();
        }
        // the speaker button: a plain id or nothing, a speed the engine speaks
        let plain_id = |s: &str| !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        self.speak_model = self.speak_model.trim().to_ascii_lowercase();
        if !plain_id(&self.speak_model) {
            self.speak_model.clear();
        }
        self.speak_voice = self.speak_voice.trim().to_ascii_lowercase();
        if !plain_id(&self.speak_voice) {
            self.speak_voice.clear();
        }
        self.guard_model = self.guard_model.trim().to_string();
        if self.guard_model.len() > 255 || self.guard_model.chars().any(|c| c.is_control() || matches!(c, '/' | '\\')) {
            self.guard_model.clear();
        }
        if !(0.5..=2.0).contains(&self.speak_speed) {
            self.speak_speed = 1.0;
        }
        // who runs Whisper: unknown values are "auto"
        self.whisper_engine = crate::whisper::native::clean_mode(&self.whisper_engine);
        // CUDA version (D133): anything but "12" or "13" means "auto"
        self.cuda_version = self.cuda_version.trim().to_ascii_lowercase();
        if self.cuda_version != "12" && self.cuda_version != "13" {
            self.cuda_version = "auto".into();
        }
        self.llama_opts = self.llama_opts.sanitize()?; // D140
        // KV cache type of the own engine: unknown values fall back to the exact default, never to an error
        self.stream_layers = crate::native::model::layer_stream::clean_setting(&self.stream_layers); // P12: anything not understood is "0"
        self.kv_type = self.kv_type.trim().to_ascii_lowercase();
        // the 4-bit cache was measured and not offered: on Qwen 2.5 0.5B the next word is the one of f16 only half of the time
        let q4 = self.kv_type == "q4_0" && std::env::var("BURITI_KV_Q4").is_ok_and(|v| v == "1");
        if self.kv_type != "q8_0" && !q4 {
            self.kv_type = "f16".into();
        }
        self.context_overflow = crate::ctxpolicy::normalize_setting(&self.context_overflow); // D234
        // A21: the gpt-oss reasoning effort; an empty value (an old file) is the default, anything else but low/medium/high is refused
        self.reasoning_effort = self.reasoning_effort.trim().to_ascii_lowercase();
        if self.reasoning_effort.is_empty() {
            self.reasoning_effort = "medium".into();
        }
        if !matches!(self.reasoning_effort.as_str(), "low" | "medium" | "high") && !crate::reasoning_effort::plant(1) {
            return Err(crate::errcode::coded("err_reasoning_effort", &[], "Invalid reasoning effort: use low, medium or high."));
        }
        self.ui_lang = crate::tray::normalize_ui_lang(&self.ui_lang); // unknown codes become "" (no error: only the tray reads it)
        // LoRA adapters (D127): absolute .gguf paths, scale 0 to 2, no repeats, a bounded number
        let mut seen: Vec<String> = Vec::new();
        for e in self.lora.iter_mut() {
            e.path = e.path.trim().trim_matches('"').to_string();
            if !crate::native::lora::valid_path(&e.path) {
                return Err(crate::errcode::coded("err_lora_path", &[], "Invalid adapter path: use the full path of a .gguf or .safetensors file."));
            }
            e.scale = crate::native::lora::clamp_scale(e.scale);
            let key = if cfg!(windows) { e.path.to_ascii_lowercase() } else { e.path.clone() };
            if seen.contains(&key) {
                return Err(crate::errcode::coded("err_lora_dup", &[], "This adapter is already in the list."));
            }
            seen.push(key);
        }
        if self.lora.len() > crate::native::lora::MAX_ADAPTERS {
            let n = crate::native::lora::MAX_ADAPTERS.to_string();
            return Err(crate::errcode::coded("err_lora_too_many", &[&n], format!("At most {n} adapters can be active.")));
        }
        Ok(self)
    }

    /// Arquivo .gguf do modelo FIM, se escolhido (caminho livre tem prioridade). `Ok(None)` = nenhum escolhido.
    pub fn fim_file(&self, paths: &Paths) -> Result<Option<PathBuf>, String> {
        let p = if !self.fim_model_path.is_empty() {
            PathBuf::from(&self.fim_model_path)
        } else if !self.fim_model.is_empty() {
            paths.models.join(&self.fim_model)
        } else {
            return Ok(None);
        };
        if !p.is_file() {
            return Err(crate::errcode::coded("err_fim_missing", &[&p.display().to_string()], format!("Autocomplete model not found: {}", p.display())));
        }
        if !is_gguf(&p) {
            return Err(crate::errcode::coded("err_fim_not_gguf", &[&p.display().to_string()], format!("The autocomplete model file is not a valid GGUF: {}", p.display())));
        }
        Ok(Some(p))
    }

    /// The draft model file (`draft_model`), if one is chosen: it must exist and start with the `GGUF` header (same checks as the
    /// model file). `Ok(None)` = none chosen. The error is plain English text (the engine logs it and shows it as a note).
    pub fn draft_file(&self) -> Result<Option<PathBuf>, String> {
        if self.draft_model.is_empty() {
            return Ok(None);
        }
        let p = PathBuf::from(&self.draft_model);
        if !p.is_file() {
            return Err(format!("draft model not found: {}", p.display()));
        }
        if !is_gguf(&p) {
            return Err(format!("the draft model file is not a valid GGUF: {}", p.display()));
        }
        Ok(Some(p))
    }

    pub fn has_model(&self) -> bool {
        !self.model.is_empty() || !self.model_path.is_empty()
    }

    /// Arquivo .gguf escolhido (caminho livre tem prioridade sobre o da pasta models/).
    pub fn model_file(&self, paths: &Paths) -> Result<PathBuf, String> {
        if crate::hfmodel::folder::selects_folder(self) {
            return crate::hfmodel::folder::resolve(paths, self); // MLX/HF model folder
        }
        let p = if !self.model_path.is_empty() {
            PathBuf::from(&self.model_path)
        } else if !self.model.is_empty() {
            paths.models.join(&self.model)
        } else {
            return Err(crate::errcode::coded("err_no_model", &[], "No model selected."));
        };
        if !p.is_file() {
            return Err(crate::errcode::coded("err_model_missing", &[&p.display().to_string()], format!("Model not found: {}", p.display())));
        }
        if !is_gguf(&p) {
            return Err(crate::errcode::coded("err_not_gguf", &[&p.display().to_string()], format!("The file is not a valid GGUF: {}", p.display())));
        }
        Ok(p)
    }
}

/// Porta padrão da interface web e da API `/v1`. Escolhida por ser pouco usada por ferramentas de
/// desenvolvimento (a 8080 e a 8081 são de Jenkins, Tomcat, proxies, servidores de desenvolvimento...).
pub const DEFAULT_WEB_PORT: u16 = 8421;
/// Quantas portas seguintes tentar quando a preferida está ocupada, antes de pedir uma qualquer ao sistema.
const PORT_SCAN: u16 = 50;

/// Abre o `TcpListener` da interface web em 127.0.0.1: tenta `preferred` e as `PORT_SCAN - 1` seguintes;
/// se todas estiverem ocupadas, deixa o sistema escolher uma livre. Devolve o listener e a porta real.
pub async fn bind_from(preferred: u16) -> Result<(tokio::net::TcpListener, u16), String> {
    let last = preferred.saturating_add(PORT_SCAN - 1);
    for p in preferred..=last {
        if let Ok(l) = tokio::net::TcpListener::bind(("127.0.0.1", p)).await {
            return Ok((l, p));
        }
    }
    let l = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.map_err(|e| crate::errcode::coded("err_no_port", &[&e.to_string()], format!("could not open any local port: {e}")))?;
    let p = l.local_addr().map_err(|e| e.to_string())?.port();
    Ok((l, p))
}

/// Porta livre para um processo filho (o llama-server): a `start` se estiver livre, senão a próxima
/// livre, senão uma qualquer. Só a sondagem: há uma janela mínima entre testar e o filho abrir a porta.
pub fn free_local_port(start: u16) -> u16 {
    for p in start..=start.saturating_add(PORT_SCAN - 1) {
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
    std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(start)
}

/// Nome de arquivo .gguf simples (sem diretórios).
/// Most per-model keep-loaded entries kept in the settings.
pub const MAX_IDLE_MODELS: usize = 64;

/// Per-model keep-loaded overrides (D146): keys are model ids (a `.gguf` file name or `mlx/<id>`), values `never`, `now` (unload right
/// after each answer, D219) or 1 to 1440 minutes. Anything else is refused (the interface only offers valid values), so a typo is not silently lost.
fn sanitize_idle_models(m: std::collections::BTreeMap<String, String>) -> Result<std::collections::BTreeMap<String, String>, String> {
    if m.len() > MAX_IDLE_MODELS {
        let n = MAX_IDLE_MODELS.to_string();
        return Err(crate::errcode::coded("err_idle_model_many", &[&n], format!("At most {n} models can have their own keep-loaded time.")));
    }
    let mut out = std::collections::BTreeMap::new();
    for (k, v) in m {
        if !valid_model_name(&k) {
            return Err(crate::errcode::coded("err_idle_model_key", &[], "Invalid model name in the keep-loaded list (use a .gguf file name from the models folder)."));
        }
        let v = v.trim().to_ascii_lowercase();
        if !matches!(v.as_str(), "never" | "now") && !v.parse::<u32>().is_ok_and(|n| (1..=1440).contains(&n)) {
            return Err(crate::errcode::coded("err_idle_model_value", &[], "Invalid keep-loaded time (use never, now, or 1 to 1440 minutes)."));
        }
        // "007" and "7" are the same time; keep one spelling
        let v = if matches!(v.as_str(), "never" | "now") { v } else { v.parse::<u32>().unwrap_or(0).to_string() };
        out.insert(k, v);
    }
    Ok(out)
}

pub fn valid_model_name(m: &str) -> bool {
    crate::hfmodel::folder::is_mlx_name(m) // MLX/HF: "mlx/<id>" names a model folder
        || (!m.is_empty()
            && !m.contains('/')
            && !m.contains('\\')
            && !m.contains("..")
            && !m.contains('\0')
            && crate::hardening::plain_file_name(m)
            && m.to_ascii_lowercase().ends_with(".gguf"))
}

/// Confere o "número mágico" GGUF nos 4 primeiros bytes.
pub fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map(|_| &magic == b"GGUF")
        .unwrap_or(false)
}

#[derive(Clone, Debug)]
pub struct Paths {
    pub home: PathBuf,
    pub models: PathBuf,
    pub engine_dir: PathBuf,
    pub history: PathBuf,
    pub settings_file: PathBuf,
}

/// Whether a data folder made by this start is for this account only: yes, unless `BURITI_PRIVATE_DATA` is 0 (also off, false, no), for
/// people who share one folder and its models between the accounts of a computer.
fn private_data(v: Option<&str>) -> bool {
    if crate::hardening::plant_a63(26) {
        return v == Some("1"); // planted: only on request
    }
    !v.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// A data folder of another account (or of an earlier Windows installation, on a disk that was moved) is refused by the system: say what to do.
fn not_ours(e: std::io::Error, home: &std::path::Path) -> std::io::Error {
    if e.kind() != std::io::ErrorKind::PermissionDenied {
        return e;
    }
    std::io::Error::new(e.kind(), format!("this account may not write in the data folder {} ({e}). It may belong to another account or to another installation of the system: an administrator can give this account access to it, or choose another folder with BURITI_HOME", home.display()))
}

impl Paths {
    /// Dados ficam ao lado do executável (`<pasta do exe>/buriti-data`),
    /// a menos que BURITI_HOME aponte para outro lugar.
    pub fn from_env() -> Self {
        let home = std::env::var_os("BURITI_HOME").map(PathBuf::from).unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                .unwrap_or_else(|| PathBuf::from("."))
                .join("buriti-data")
        });
        Self {
            models: home.join("models"),
            engine_dir: home.join("engine"),
            history: home.join("history"),
            settings_file: home.join("settings.json"),
            home,
        }
    }

    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        if !self.home.exists() || crate::hardening::plant_a63(27) {
            // a data folder made by this start belongs to this user; one that was there keeps what its owner chose (it may be shared on purpose)
            std::fs::create_dir_all(&self.home)?;
            if private_data(std::env::var("BURITI_PRIVATE_DATA").ok().as_deref()) {
                crate::fsafe::tighten_dir(&self.home);
                // a disk without access lists refuses this: the start goes on
                if let Err(e) = crate::winacl::owner_only(&self.home) {
                    eprintln!("Note: the data folder keeps the permissions of the folder above it ({e}).");
                }
            }
        }
        std::fs::create_dir_all(&self.models).map_err(|e| not_ours(e, &self.home))?;
        if !self.engine_dir.exists() {
            crate::fsafe::ensure_private_dir(&self.engine_dir).map_err(|e| not_ours(e, &self.home))?;
        }
        // the history folder holds the names and sizes of the saved chats: 0700 on Unix (an existing folder is repaired)
        crate::fsafe::ensure_private_dir(&self.history)
    }

    /// A chave do histórico NÃO fica na pasta do executável, e sim no perfil do usuário
    /// (copiar/compartilhar a pasta do Buriti não leva a chave junto).
    pub fn key_file(&self) -> PathBuf {
        if let Some(p) = std::env::var_os("BURITI_KEY_FILE") {
            return PathBuf::from(p);
        }
        let env = |k: &str| std::env::var_os(k).map(PathBuf::from);
        let base = if cfg!(windows) {
            env("APPDATA")
        } else if cfg!(target_os = "macos") {
            env("HOME").map(|h| h.join("Library").join("Application Support"))
        } else {
            env("XDG_CONFIG_HOME").or_else(|| env("HOME").map(|h| h.join(".config")))
        };
        base.unwrap_or_else(|| self.home.clone()).join("Buriti").join("key.bin")
    }

    /// Última porta web usada (os editores guardam a URL da API: a porta não deve mudar à toa).
    pub fn port_file(&self) -> PathBuf {
        self.home.join("port.txt")
    }

    /// Escolhe e abre a porta da interface web. `BURITI_PORT` manda (e falha com mensagem clara se estiver
    /// ocupada); sem ela, usa a última porta salva (ou o padrão) e, se estiver ocupada, a próxima livre.
    /// Devolve também um aviso a mostrar quando a porta preferida estava ocupada.
    pub async fn bind_web(&self) -> Result<(tokio::net::TcpListener, u16, Option<String>), String> {
        if let Ok(v) = std::env::var("BURITI_PORT") {
            let port: u16 = v.trim().parse().map_err(|_| format!("BURITI_PORT is invalid: \"{v}\" (use a number from 1024 to 65535)"))?;
            let l = tokio::net::TcpListener::bind(("127.0.0.1", port))
                .await
                .map_err(|e| format!("Port {port} (BURITI_PORT) is not available: {e}. Choose another one or remove the variable."))?;
            return Ok((l, port, None));
        }
        let saved = std::fs::read_to_string(self.port_file()).ok().and_then(|s| s.trim().parse::<u16>().ok()).filter(|p| *p >= 1024);
        let preferred = saved.unwrap_or(DEFAULT_WEB_PORT);
        let (l, port) = bind_from(preferred).await?;
        let note = (port != preferred).then(|| format!("Port {preferred} is busy; Buriti uses {port}. If an editor was set up with the old API URL, update it."));
        if saved != Some(port) {
            // the port of the LAST instance started (editors keep their API URL); atomic so a reader never sees half a number
            let _ = crate::fsafe::write_atomic(&self.port_file(), port.to_string().as_bytes());
        }
        Ok((l, port, note))
    }

    /// Chave da API compatível com a OpenAI (`/v1`), no mesmo lugar da chave do histórico: no perfil do
    /// usuário, não ao lado do executável.
    pub fn api_key_file(&self) -> PathBuf {
        self.key_file().with_file_name("api-key.txt")
    }

    /// Lê a chave da API ou cria uma nova (32 bytes aleatórios em hexadecimal, prefixo `buriti-`).
    pub fn load_or_create_api_key(&self) -> Result<String, String> {
        let file = self.api_key_file();
        let valid = |file: &Path| std::fs::read_to_string(file).ok().map(|s| s.trim().to_string()).filter(|s| s.len() >= 32 && s.is_ascii());
        if let Some(s) = valid(&file) {
            return Ok(s);
        }
        // two instances starting together must not each create a different key: create under the lock, after looking again
        let _g = crate::fsafe::lock(&file)?;
        if let Some(s) = valid(&file) {
            return Ok(s);
        }
        self.new_api_key()
    }

    /// Gera e grava uma chave nova (a antiga deixa de valer).
    pub fn new_api_key(&self) -> Result<String, String> {
        let mut raw = [0u8; 32];
        getrandom::fill(&mut raw).map_err(|e| format!("no source of randomness: {e}"))?;
        let key = format!("buriti-{}", raw.iter().map(|b| format!("{b:02x}")).collect::<String>());
        let file = self.api_key_file();
        write_private(&file, key.as_bytes()).map_err(|e| crate::errcode::coded("err_key_write", &[&e.to_string()], format!("could not write the API key: {e}")))?;
        Ok(key)
    }

    /// Caminho do binário do motor. NÃO é editável pela web (evita que a API execute
    /// binários arbitrários); só via variável BURITI_ENGINE.
    pub fn engine_binary(&self) -> PathBuf {
        if let Some(p) = std::env::var_os("BURITI_ENGINE") {
            return PathBuf::from(p);
        }
        let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        // the CUDA package (D133), when it is the active one and complete
        if self.cuda_active() {
            if let Some(p) = find_file(&self.cuda_engine_dir(), name, 3) {
                return p;
            }
        }
        let direct = self.engine_dir.join(name);
        if direct.is_file() {
            return direct;
        }
        find_file(&self.engine_dir, name, 3).unwrap_or(direct)
    }

    /// Where the CUDA package of llama.cpp is extracted (D133): its own folder, so the CPU/Vulkan package stays as it was.
    pub fn cuda_engine_dir(&self) -> PathBuf {
        self.home.join("engine-cuda")
    }

    /// Is the CUDA package the one to start? (`engine-backend.txt` says `cuda` and its server binary is there.)
    pub fn cuda_active(&self) -> bool {
        let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        std::fs::read_to_string(self.home.join("engine-backend.txt")).is_ok_and(|s| s.trim() == "cuda") && find_file(&self.cuda_engine_dir(), name, 3).is_some()
    }

    /// Where the whisper.cpp package is extracted (D122). Separate from the llama.cpp one.
    pub fn whisper_engine_dir(&self) -> PathBuf {
        self.home.join("whisper-engine")
    }

    /// The Whisper models (`ggml-*.bin`).
    pub fn whisper_models_dir(&self) -> PathBuf {
        self.home.join("whisper-models")
    }

    /// An empty directory given to `--public` (the static files whisper-server would serve): nothing is ever in it.
    pub fn whisper_public_dir(&self) -> PathBuf {
        self.home.join("whisper-public")
    }

    /// The (empty) working directory of the whisper-server process: it never sees anything else of Buriti's data.
    pub fn whisper_work_dir(&self) -> PathBuf {
        self.home.join("whisper-work")
    }

    /// Path of `whisper-server`. Not editable from the web, like `engine_binary`: only the `BURITI_WHISPER_ENGINE` variable.
    pub fn whisper_binary(&self) -> PathBuf {
        if let Some(p) = std::env::var_os("BURITI_WHISPER_ENGINE") {
            return PathBuf::from(p);
        }
        let name = if cfg!(windows) { "whisper-server.exe" } else { "whisper-server" };
        let dir = self.whisper_engine_dir();
        let direct = dir.join(name);
        if direct.is_file() {
            return direct;
        }
        find_file(&dir, name, 3).unwrap_or(direct)
    }

    pub fn load_settings(&self) -> Settings {
        std::fs::read_to_string(&self.settings_file)
            .ok()
            .and_then(|s| serde_json::from_str::<Settings>(&s).ok())
            .and_then(|s| s.sanitize().ok())
            .unwrap_or_default()
    }

    pub fn save_settings(&self, s: &Settings) -> std::io::Result<()> {
        let json = serde_json::to_string_pretty(s).map_err(std::io::Error::other)?;
        // a whole-file replace (the caller holds the complete Settings, nothing is read back first): atomic, last writer wins
        crate::fsafe::write_atomic_with(&self.settings_file, json.as_bytes(), true)
    }
}

pub fn find_file_pub(dir: &Path, name: &str, depth: u8) -> Option<PathBuf> {
    find_file(dir, name, depth)
}

fn find_file(dir: &Path, name: &str, depth: u8) -> Option<PathBuf> {
    if depth == 0 {
        return None;
    }
    let mut subdirs = Vec::new();
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_file() && e.file_name().to_string_lossy() == name {
            return Some(p);
        }
        if p.is_dir() {
            subdirs.push(p);
        }
    }
    subdirs.into_iter().find_map(|d| find_file(&d, name, depth - 1))
}

#[cfg(test)]
mod port_tests {
    use super::*;

    #[tokio::test]
    async fn skips_busy_port() {
        // ocupa uma porta qualquer; pedir exatamente essa tem de devolver OUTRA, já aberta e usável
        let busy = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let busy_port = busy.local_addr().unwrap().port();
        let (l, p) = bind_from(busy_port).await.unwrap();
        assert_ne!(p, busy_port);
        assert_eq!(l.local_addr().unwrap().port(), p);
        // libera a ocupada: abrir de novo a partir dela funciona (não exige que seja a mesma, outros testes usam portas)
        drop(l);
        drop(busy);
        assert!(bind_from(busy_port).await.is_ok());
    }

    #[test]
    fn free_port_skips_busy_port() {
        let busy = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let busy_port = busy.local_addr().unwrap().port();
        let p = free_local_port(busy_port);
        assert_ne!(p, busy_port);
        assert!(p >= 1024);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_defaults_to_auto_and_is_normalized() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.parallel, "auto", "a settings file from before D92 still loads");
        let ok = |p: &str| Settings { parallel: p.into(), ..Settings::default() }.sanitize().unwrap().parallel;
        assert_eq!((ok("1"), ok(" 4 "), ok("AUTO")), ("1".to_string(), "4".to_string(), "auto".to_string()));
        assert_eq!((ok("0"), ok("100"), ok("lots")), ("auto".to_string(), "auto".to_string(), "auto".to_string()));
    }

    /// A21: `reasoning_effort` round trip, old files, validation. Planted: `BURITI_PLANT_A21_EFFORT=1` (an invalid value passes).
    #[test]
    fn reasoning_effort_defaults_to_medium_round_trips_and_refuses_invalid_values() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.reasoning_effort, "medium", "a settings file from before 0.8.6 still loads");
        assert_eq!(Settings::default().reasoning_effort, "medium");
        let set = |v: &str| Settings { reasoning_effort: v.into(), ..Settings::default() }.sanitize();
        for l in ["low", "medium", "high"] {
            let s = set(l).unwrap();
            let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
            assert_eq!(back.reasoning_effort, l, "round trip {l}");
        }
        assert_eq!(set(" HIGH ").unwrap().reasoning_effort, "high", "case and spaces");
        assert_eq!(set("").unwrap().reasoning_effort, "medium", "empty = default");
        for bad in ["extreme", "none", "low;x", "1"] {
            let e = set(bad).unwrap_err();
            assert!(e.contains("err_reasoning_effort") || e.contains("Invalid reasoning effort"), "{bad}: {e}");
        }
    }

    #[test]
    fn context_overflow_defaults_to_window_and_is_validated() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.context_overflow, "window", "a settings file from before D234 still loads");
        let ok = |v: &str| Settings { context_overflow: v.into(), ..Settings::default() }.sanitize().unwrap().context_overflow;
        assert_eq!((ok("stop"), ok(" Middle "), ok("window")), ("stop".to_string(), "middle".to_string(), "window".to_string()));
        for bad in ["", "cut", "stop;x", "auto"] {
            assert_eq!(ok(bad), "window", "{bad}");
        }
    }

    #[test]
    fn kv_type_defaults_to_f16_and_is_validated() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.kv_type, "f16", "a settings file from before kv_type still loads, with today's behavior");
        assert_eq!(Settings::default().kv_type, "f16");
        let ok = |v: &str| Settings { kv_type: v.into(), ..Settings::default() }.sanitize().unwrap().kv_type;
        assert_eq!((ok("q8_0"), ok(" Q8_0 "), ok("f16")), ("q8_0".to_string(), "q8_0".to_string(), "f16".to_string()));
        for bad in ["", "q4_0", " Q4_0", "q4", "q8", "q8_0;x", "auto"] {
            assert_eq!(ok(bad), "f16", "{bad}");
        }
    }

    #[test]
    fn stream_layers_is_off_by_default_and_cleaned() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.stream_layers, "0", "a settings file from before layer streaming loads with it off");
        assert_eq!(Settings::default().stream_layers, "0");
        let ok = |v: &str| Settings { stream_layers: v.into(), ..Settings::default() }.sanitize().unwrap().stream_layers;
        assert_eq!((ok("auto"), ok(" AUTO "), ok("12"), ok("0")), ("auto".to_string(), "auto".to_string(), "12".to_string(), "0".to_string()));
        for bad in ["", "-3", "many", "1e3", "12345", "auto;x"] {
            assert_eq!(ok(bad), "0", "{bad}");
        }
    }

    #[test]
    fn transcribe_engine_and_whisper_model_are_validated() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!((old.transcribe_engine.as_str(), old.whisper_model.as_str()), ("auto", ""), "a file from before D122 still loads");
        let ok = |e: &str, m: &str| Settings { transcribe_engine: e.into(), whisper_model: m.into(), ..Settings::default() }.sanitize().unwrap();
        assert_eq!(ok(" Whisper ", " Small ").transcribe_engine, "whisper");
        assert_eq!(ok("whisper", " Small ").whisper_model, "small");
        assert_eq!(ok("VOXTRAL", "").transcribe_engine, "voxtral");
        assert_eq!(ok("Cohere", "").transcribe_engine, "cohere");
        assert_eq!(ok("Qwen3-ASR-1.7B", "").transcribe_engine, "qwen3-asr-1.7b");
        assert_eq!(ok("TinyASR", "").transcribe_engine, "tinyasr");
        let lang = |l: &str| Settings { tinyasr_language: l.into(), ..Settings::default() }.sanitize().unwrap().tinyasr_language;
        assert_eq!((lang(" PT "), lang("es"), lang("fr"), lang("auto"), lang("../x"), old.tinyasr_language.as_str()), ("pt".to_string(), "es".to_string(), String::new(), String::new(), String::new(), ""));
        assert!(!old.cohere_clean);
        assert_eq!(ok("auto", "").transcribe_engine, "auto");
        for bad in ["", "ollama", "qwen3-asr-4b", "whisper;rm", "../whisper"] {
            assert_eq!(ok(bad, "").transcribe_engine, "auto", "{bad}");
        }
        for bad in ["huge", "../tiny", "ggml-tiny.bin", "C:\\x"] {
            assert_eq!(ok("whisper", bad).whisper_model, "", "{bad}");
        }
    }

    #[test]
    fn the_speaker_button_settings_are_validated_and_old_files_get_the_defaults() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!((old.speak_model.as_str(), old.speak_voice.as_str(), old.speak_speed), ("", "", 1.0), "a settings file from before the button still loads");
        let ok = |m: &str, v: &str, s: f32| Settings { speak_model: m.into(), speak_voice: v.into(), speak_speed: s, ..Settings::default() }.sanitize().unwrap();
        let g = ok(" Kitten-TTS-2-Nano-PT ", "Juliana", 1.25);
        assert_eq!((g.speak_model.as_str(), g.speak_voice.as_str(), g.speak_speed), ("kitten-tts-2-nano-pt", "juliana", 1.25));
        for bad in ["../x", "a b", "C:\\x", "x;y", "a/b", "a".repeat(65).as_str()] {
            let s = ok(bad, bad, 1.0);
            assert_eq!((s.speak_model.as_str(), s.speak_voice.as_str()), ("", ""), "{bad}");
        }
        for bad in [0.0f32, 0.49, 2.01, 9.0, f32::NAN, f32::INFINITY, -1.0] {
            assert_eq!(ok("", "", bad).speak_speed, 1.0, "{bad}");
        }
        assert_eq!(ok("", "", 0.5).speak_speed, 0.5);
        assert_eq!(ok("", "", 2.0).speak_speed, 2.0);
    }

    #[test]
    fn whisper_engine_is_validated_and_old_files_get_auto() {
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.whisper_engine, "auto", "a settings file from before the built-in engine still loads");
        let ok = |e: &str| Settings { whisper_engine: e.into(), ..Settings::default() }.sanitize().unwrap().whisper_engine;
        assert_eq!((ok("native").as_str(), ok(" SERVER ").as_str(), ok("auto").as_str()), ("native", "server", "auto"));
        for bad in ["", "whisper.cpp", "native;rm", "../server", "own"] {
            assert_eq!(ok(bad), "auto", "{bad}");
        }
    }

    #[test]
    fn processor_and_device_are_normalized() {
        let ok = |p: &str, d: &str| Settings { processor: p.into(), gpu_device: d.into(), ..Settings::default() }.sanitize().unwrap();
        assert_eq!((ok("GPU", " backend:vulkan ").processor, ok("GPU", " backend:vulkan ").gpu_device), ("gpu".to_string(), "backend:vulkan".to_string()));
        assert_eq!(ok("cpu", "best").processor, "cpu");
        assert_eq!(ok("quantum", "best").processor, "auto", "an unknown processor falls back to auto, not to an error");
        assert_eq!(ok("auto", "   ").gpu_device, "best");
        assert_eq!(ok("auto", "NVIDIA\u{0}\nGeForce").gpu_device, "NVIDIAGeForce", "control characters are dropped");
        assert_eq!(ok("auto", &"x".repeat(500)).gpu_device.len(), 100);
        let d = Settings::default();
        assert_eq!((d.processor.as_str(), d.gpu_device.as_str()), ("auto", "best"));
    }

    #[test]
    fn a_new_install_starts_with_the_own_engine_and_a_saved_choice_is_kept() {
        assert_eq!(Settings::default().engine_kind, "native", "D193: the own engine is selected by default");
        let kept: Settings = serde_json::from_str(r#"{"engine_kind":"llama"}"#).unwrap();
        assert_eq!(kept.engine_kind, "llama", "a user who chose llama.cpp keeps it");
    }

    #[test]
    fn old_settings_files_without_the_new_fields_still_load() {
        let s: Settings = serde_json::from_str(r#"{"model":"a.gguf","engine_kind":"native"}"#).unwrap();
        assert_eq!((s.processor.as_str(), s.gpu_device.as_str()), ("auto", "best"));
        assert_eq!(s.native_gpu_layers, 0, "0 = automatic (a68)");
        assert_eq!(Settings { native_gpu_layers: 5000, ..Settings::default() }.sanitize().unwrap().native_gpu_layers, 999);
        assert_eq!((s.fim_model.as_str(), s.fim_model_path.as_str(), s.fim_mode.as_str()), ("", "", "auto"));
    }

    #[test]
    fn fim_settings_round_trip_and_old_files_get_the_defaults() {
        // a file written before the settings control existed: no fim_* keys at all
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.fim_mode, "auto", "default: the dedicated model is used when one is chosen and fits");
        // the control writes these keys and a reload gives them back
        let s = Settings { fim_mode: "off".into(), fim_model: "coder.gguf".into(), ..Settings::default() }.sanitize().unwrap();
        let back: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!((back.fim_mode.as_str(), back.fim_model.as_str()), ("off", "coder.gguf"));
    }

    #[test]
    fn fim_settings_are_validated_like_model_paths() {
        let ok = |m: &str, p: &str, mode: &str| Settings { fim_model: m.into(), fim_model_path: p.into(), fim_mode: mode.into(), ..Settings::default() }.sanitize();
        assert_eq!(ok("", "", "OFF").unwrap().fim_mode, "off");
        assert_eq!(ok("", "", "turbo").unwrap().fim_mode, "auto", "unknown mode falls back to auto");
        assert!(ok("../x.gguf", "", "auto").is_err());
        assert!(ok("x.bin", "", "auto").is_err());
        assert!(ok("", "relative/x.gguf", "auto").is_err());
        assert!(ok("", "C:\\m\\x.txt", "auto").is_err());
        assert!(ok("coder.gguf", "", "auto").is_ok());
        let paths = Paths::from_env();
        let s = Settings::default();
        assert_eq!(s.fim_file(&paths), Ok(None));
        let missing = Settings { fim_model: "nao-existe-fim.gguf".into(), ..Settings::default() };
        assert!(missing.fim_file(&paths).is_err());
    }

    #[test]
    fn draft_model_setting_is_validated_like_a_model_path() {
        let ok = |p: &str| Settings { draft_model: p.into(), ..Settings::default() }.sanitize();
        assert_eq!(Settings::default().draft_model, "", "off by default");
        assert_eq!(ok("").unwrap().draft_model, "");
        assert!(ok("relative/x.gguf").is_err());
        assert!(ok("C:\\m\\x.txt").is_err());
        assert!(ok("/m/x.bin").is_err());
        assert!(ok("/m/x\0.gguf").is_err());
        let abs = if cfg!(windows) { "C:\\m\\draft.gguf" } else { "/m/draft.gguf" };
        assert_eq!(ok(&format!("  \"{abs}\" ")).unwrap().draft_model, abs, "spaces and quotes are trimmed");
        // an old settings file without the field loads with it off
        let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
        assert_eq!(old.draft_model, "");
        // missing file and a file without the GGUF header are refused when the engine looks for it
        let missing = Settings { draft_model: abs.into(), ..Settings::default() };
        assert!(missing.draft_file().is_err());
        assert_eq!(Settings::default().draft_file(), Ok(None));
    }
}

#[cfg(test)]
mod write_private_tests {
    #[test]
    fn a63_a_model_name_is_a_plain_file_name_on_every_system() {
        for ok in ["qwen3-0.6b-q4_k_m.gguf", "Phi 4 (mini).Q4_K_M.gguf", "mod\u{ea}lo.GGUF", "m-00001-of-00003.gguf", "console.gguf", "com10.gguf"] {
            assert!(super::valid_model_name(ok), "{ok}");
        }
        for bad in ["x:y.gguf", "C:x.gguf", "a.txt:s.gguf", "NUL.gguf", "con.gguf", "com1.x.gguf", "LPT9.gguf", "a?.gguf", "a*.gguf", "a|b.gguf", "a\nb.gguf", " a.gguf", ".gguf"] {
            assert!(!super::valid_model_name(bad), "{bad:?}");
        }
    }

    use super::write_private;

    #[test]
    fn a_secret_is_written_in_a_new_private_folder_and_an_old_folder_is_left_alone() {
        let base = std::env::temp_dir().join(format!("buriti-wp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        // a new folder: created, the secret inside, rewritten without leftovers
        let f = base.join("profile").join("key.bin");
        write_private(&f, b"0123456789").unwrap();
        write_private(&f, b"abc").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"abc");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&base.join("profile")), 0o700, "the folder this call created");
            assert_eq!(mode(&f), 0o600);
            // a folder that already existed keeps its mode; a file that already existed is tightened
            std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o755)).unwrap();
            let g = base.join("old.bin");
            std::fs::write(&g, b"x").unwrap();
            std::fs::set_permissions(&g, std::fs::Permissions::from_mode(0o644)).unwrap();
            write_private(&g, b"y").unwrap();
            assert_eq!(mode(&base), 0o755, "an existing folder is not changed");
            assert_eq!(mode(&g), 0o600);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Plant `BURITI_PLANT_A63_SEC=26`: a new data folder is private only on request.
    #[test]
    fn a63_a_new_data_folder_is_private_unless_switched_off() {
        for on in [None, Some(""), Some("1"), Some("yes")] {
            assert!(super::private_data(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "False", "no"] {
            assert!(!super::private_data(Some(off)), "{off:?}");
        }
    }

    /// Unix: the data folder that a start creates is 0700; one that was there keeps its mode (plant 27 changes it).
    #[cfg(unix)]
    #[test]
    fn a63_a_new_data_folder_is_private_and_an_old_one_is_left_alone() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("buriti-a63-home-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&base).unwrap();
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let paths = |home: std::path::PathBuf| super::Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home };
        let new = paths(base.join("new"));
        new.ensure_dirs().unwrap();
        assert_eq!(mode(&new.home), 0o700);
        assert!(new.models.is_dir() && new.engine_dir.is_dir());
        assert_eq!(mode(&new.engine_dir), 0o700);
        new.save_settings(&super::Settings::default()).unwrap();
        assert_eq!(mode(&new.settings_file), 0o600);
        let crate::instance::Take::Got(lock) = crate::instance::take(&new.home).unwrap() else { panic!("the lock of a new folder") };
        assert_eq!(mode(&crate::instance::lock_path(&new.home)), 0o600, "as created");
        drop(lock);
        let old = paths(base.join("old"));
        std::fs::create_dir_all(&old.home).unwrap();
        std::fs::set_permissions(&old.home, std::fs::Permissions::from_mode(0o755)).unwrap();
        old.ensure_dirs().unwrap();
        assert_eq!(mode(&old.home), 0o755, "a folder that was there is not changed");
        let _ = std::fs::remove_dir_all(&base);
    }
}
