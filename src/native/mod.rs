//! Motor próprio do Buriti (fase 2): inferência em Rust puro, sem llama.cpp.
//!
//! Hoje: arquitetura Qwen2 (Qwen 2.5), quantizações Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K/F16/BF16/F32,
//! só CPU, com kernels AVX2 explícitos (reserva genérica em outras CPUs) e prefill em lote.
//! É experimental e mais lento que o llama.cpp.

mod audio;
pub(crate) mod readahead; // the model file is read in order before the load (a68); a75: before every use of a weight file
pub(crate) mod threadtune; // autotuned thread count behind BURITI_AUTOTUNE_THREADS=1, off by default (P22, a55)
mod armperf; // ARM64 performance candidates behind default-off switches (a37, docs/CI.md perf-arm)
pub(crate) mod a77_dec; // decode-speed candidates of round a77, each behind its own switch, same bits (RoPE once per token, awake workers, sampler)
#[cfg(test)]
mod a77_dec_tests;
pub(crate) mod f16;
pub(crate) mod kvq8;
pub(crate) mod kvq4; // the 4-bit KV cache, experimental (a70)
pub(crate) mod ggml_tables; // the IQ tables are also read by the tests of the IQ quantizers (src/quantize/tests_iq.rs)
pub(crate) mod gguf;
mod gguf_split;
mod gpu_run; // the GPU passes of a request, whole model or divided with the CPU (a68)
pub(crate) mod hidden_tap;
mod splitmap;
#[cfg(test)]
mod gguf_split_tests;
#[cfg(test)]
mod a39_tests; // round a39 security fixes: GGUF array bounds, layer shape check (PARSE-03, PARSE-04)
mod gemma4_mix; // Gemma 4: pictures and sound in one prompt (a69)
mod kernels;
mod mxfp4;
mod nvfp4; // NVFP4 weights (ggml 40): UE4M3 sub-block scales + E2M1 nibbles, and the per-expert outer scale (round a47)
mod lowbit;
mod hadamard; // the activation transform of rotated weights, Ternary Bonsai 2 (a70)
pub(crate) mod lora;
pub(crate) mod lora_p0;
mod quant_ik;
mod quant_ik_wide; // one decode of each IQ weight block for 16 prefill tokens (A32)
pub(crate) mod model;
pub(crate) mod quant;
mod repack;
mod repack_ik;
#[cfg(target_arch = "x86_64")]
mod repack_vnni; // the same repacked kernels with the VNNI instructions (a67)
#[cfg(target_arch = "x86_64")]
mod repack_avx512; // the same repacked kernels with 512-bit registers (a68)
#[cfg(target_arch = "x86_64")]
pub(crate) mod x512; // the 512-bit operations, their emulation and the decision to use them (a68)
pub(crate) mod repack_iq; // the IQ formats in 8-row interleaved blocks, adaptive (A38)
#[cfg(target_arch = "x86_64")]
mod repack_iq_vnni; // the IQ kernels of round a77 with VNNI, 256 and 512 bits (a77)
mod loadmem;
mod prefix_share;
mod slots;
mod lora_pool; // the adapters that a request chooses (a70)
mod warm;
mod chat_stash; // the KV of the conversation left behind, in memory (P25)
pub(crate) mod expert_split; // which experts of a MoE live on the card (ROADMAP 153, a71): the pure decisions
mod expert_start; // the same split at the load, off unless BURITI_EXPERT_SPLIT=1 (a72)
pub(crate) mod expert_load; // DS-6: tokens per expert per layer of the last answer, off by default (A55)
pub(crate) mod chat_generic; // the generic Jinja chat path, a fallback (A33)
#[cfg(test)]
mod chat_generic_tests;
#[cfg(test)]
mod chat_generic_tools_tests; // tools, the parsed-template cache and long conversations through the generic path (a34)
mod prefix_cache;
#[cfg(test)]
mod prefix_cache_tests;
#[cfg(test)]
mod conv_state_tests; // saved conversation state (A28)
#[cfg(test)]
mod warm_tests;
#[cfg(test)]
mod tool_real_tests;
mod batch;
mod draft;
mod forced_draft; // the text a grammar forces, proposed as a draft (A70)
pub(crate) mod think_limit; // the thinking of a reasoning model, cut short on request (A64)
#[cfg(test)]
mod draft_tests;
#[cfg(test)]
mod thread_tests;
#[cfg(test)]
mod lastskip_tests;
#[cfg(test)]
mod prefill_bench;
#[cfg(test)]
mod noise_probe;
pub(crate) mod spec; // `last_report()` is read by the "Help us" battery (A68)
#[cfg(test)]
pub(crate) mod spec_state_tests;
#[cfg(test)]
mod slots_tests;
#[cfg(test)]
mod repack_exp;
#[cfg(test)]
mod reuse_tests;
#[cfg(test)]
mod lora_reuse_tests;
#[cfg(test)]
mod lora_request_tests;
#[cfg(test)]
pub(crate) mod a44_reuse_tests;
#[cfg(test)]
mod fim_tests;
#[cfg(test)]
mod json_tests;
#[cfg(test)]
mod logprobs_tests;
#[cfg(test)]
mod r1_real_tests;
#[cfg(test)]
pub(crate) use stopper::Stopper; // with `Utf8Stream`, for the pure tests of `crate::logprobs`, which drive both as `run` does
mod stopper;
// chat through a model split between computers (pipeline_run.rs, a23 item 77); a child module to reuse the sampler and the SSE helpers
#[path = "split_chat.rs"]
mod split_chat;
mod tekken;
mod tokenizer;
mod laguna;
mod nemotron_h;
mod nemochonk;
mod glm;
// DeepSeek-V4.1 (`deepseek41`), experimental, never run on real weights (ROADMAP item 51).
mod dsv41;
pub(crate) use tokenizer::Tokenizer;
mod ucat;
mod gptoss;
pub(crate) mod clef; // (A40) Cloudflare Clef decision models: the joint schema head and the backbone driver (Qwen3.5 engine, arch `clef`)
pub(crate) mod muse; // Muse Glimmer chat format and output splitter (ROADMAP item 128, experimental)
pub(crate) mod whisper;
pub(crate) mod cohere_asr; // Cohere Transcribe 2 Nano, speech to text beside Whisper, experimental (a70, ROADMAP item 149)
pub(crate) mod qwen3_asr; // Qwen3-ASR 0.6B and 1.7B, speech to text beside Whisper, experimental (a71)
pub(crate) mod tinyasr; // TinyASR (Telegram), pack en-es-it-pt, speech to text beside Whisper, experimental (a74)
pub(crate) mod mla;
#[path = "deepseek2/pretok.rs"]
mod ds2_pretok;
pub(crate) use ds2_pretok::split as ds2_pretok_split; // the same cut for the vocabulary trainer of `crate::tinydata` (a72)
pub(crate) mod vision;
pub(crate) mod vmath;

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::json;
use tokio::sync::mpsc;

use crate::{
    config::{Paths, Settings},
    engine::{self, ByteStream, ChatMsg, ChatRequest, CompletionRequest, Engine, EngineStatus, SamplingOpts},
};
use model::{Model, Session};
pub(crate) use tokenizer::Utf8Stream;

/// O backend de GPU (D69): o modelo inteiro na placa, um token por submissão e prefill em lote. Sem a feature `gpu` o tipo existe mas
/// nunca é construído.
#[cfg(feature = "gpu")]
type Gpu = crate::gpu::model::GpuModel;
#[cfg(not(feature = "gpu"))]
type Gpu = std::convert::Infallible;

struct Loaded {
    model: Model,
    /// torre de visão (`<modelo>.mmproj.gguf` ao lado do modelo; só no formato SmolVLM), se existir e combinar com o modelo
    vision: Option<vision::Tower>,
    /// audio encoder of the same `<model>.mmproj.gguf` pair (Voxtral, D100) and the languages the file declares; CPU only
    audio: Option<(audio::AudioMmproj, Vec<String>, audio::Pooling)>,
    /// Gemma 4 audio tower (A20-G4AUD) of the same mmproj file; CPU only
    g4audio: Option<audio::g4::G4Mmproj>,
    session: Arc<Mutex<Session>>,
    pool: rayon::ThreadPool,
    /// extra sessions for requests that run at the same time (D92); empty = one request at a time
    slots: slots::Slots,
    /// se existe, o forward (prefill e geração) roda na GPU e o KV cache fica na memória de vídeo; `session` só guarda os tokens e os logits
    gpu: Option<Gpu>,
    /// aviso para a interface (em português; a interface o traduz por padrão de texto): onde está calculando ou por que a GPU não foi usada
    note: String,
    /// trie dos bytes do vocabulário, para a saída restrita por gramática (D82); montada na primeira vez que um pedido a usa
    trie: std::sync::OnceLock<Arc<crate::grammar::TokenTrie>>,
    /// draft model of speculative decoding (`draft.rs`, setting `draft_model`); only the chat model has one
    draft: Option<Arc<draft::DraftModel>>,
    /// which model file this is, for the saved conversation states (`convstate.rs`); `None` = no states are kept
    identity: Option<String>,
    /// adapters read because a request asked for them (a70)
    adapters: lora_pool::Pool,
    /// experts of a mixture that live on the card (a72); `None` unless it was asked for and possible
    expert_split: Option<expert_start::Split>,
    /// MUST stay the LAST field: fields drop in declaration order, so the heap is trimmed after everything above is freed, also when the
    /// last `Arc<Loaded>` is held by a request or the warm-up thread and the model dies after `stop()` (A34-MEM-1)
    _trim: TrimOnDrop,
}

/// Hands the freed heap back to the system when it is dropped. See `Loaded::_trim`.
#[derive(Default)]
struct TrimOnDrop;

impl Drop for TrimOnDrop {
    fn drop(&mut self) {
        if plant_mem() != 1 {
            release_heap_after_unload();
        }
    }
}

/// Planted bugs of A34-MEM (tests only): `BURITI_PLANT_A34_MEM=<n>`; 1 = the drop guard does nothing, 2 = the unload trim never runs.
fn plant_mem() -> u32 {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A34_MEM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
    }
    #[cfg(not(test))]
    {
        0
    }
}

impl Loaded {
    fn trie(&self) -> Arc<crate::grammar::TokenTrie> {
        self.trie
            .get_or_init(|| {
                let tok = &self.model.tok;
                // D103: the two tool-call tags are special tokens, but a forced call (`tool_choice`) has to be able to write them
                // A19: and the markers of the other call formats (`tools/forced_more.rs`: `[TOOL_CALLS]`, `[ARGS]`, `<|tool_call|>`, the DeepSeek and GigaChat markers)
                let tag = |id: u32| Some(tok.token_bytes(id)).filter(|b| b == b"<tool_call>" || b == b"</tool_call>" || crate::tools::forced_more::is_marker(b));
                Arc::new(crate::grammar::TokenTrie::build(tok.vocab_size(), |id| tok.text_token_bytes(id).or_else(|| tag(id))))
            })
            .clone()
    }
}

enum State {
    Stopped,
    Loading,
    Ready(Arc<Loaded>),
    Error(String),
}

/// O que fazer com o modelo FIM dedicado (D78), decidido por `fim::fim_plan` quando o modelo do chat fica pronto.
struct FimJob {
    path: std::path::PathBuf,
    threads: usize,
    ctx: usize,
    /// o plano (JSON da rota) que levou a esta carga
    plan: Option<serde_json::Value>,
}

enum FimState {
    /// modo compartilhado (ou desligado, ou sem modelo): nada carregado
    Off,
    /// modo `dedicated_on_demand` antes do primeiro pedido FIM (ou depois de descartado por inatividade)
    Idle(FimJob),
    Loading,
    Ready(Arc<Loaded>),
}

/// O segundo modelo (autocompletar) com a sua própria sessão e KV cache. Os pedidos com `suffix` vão para ele quando está pronto;
/// em qualquer outro estado o modelo do chat atende (modo compartilhado), então a carga nunca bloqueia nem quebra o chat.
struct FimSlot {
    state: Mutex<FimState>,
    last_used: Mutex<Instant>,
}

pub struct NativeEngine {
    paths: Paths,
    state: Arc<Mutex<State>>,
    /// cada start/stop incrementa; uma carga antiga que termina tarde é descartada
    epoch: Arc<AtomicU64>,
    fim: Arc<FimSlot>,
}

impl NativeEngine {
    pub fn new(paths: Paths) -> Self {
        Self { paths, state: Arc::new(Mutex::new(State::Stopped)), epoch: Arc::new(AtomicU64::new(0)), fim: Arc::new(FimSlot { state: Mutex::new(FimState::Off), last_used: Mutex::new(Instant::now()) }) }
    }

    /// Modelo que atende um pedido: o FIM dedicado para `suffix` (se pronto); o do chat em todo o resto. Com FIM em espera
    /// (`dedicated_on_demand`) o primeiro pedido dispara a carga em segundo plano e é atendido pelo modelo do chat.
    fn route(&self, main: &Arc<Loaded>, has_suffix: bool) -> Arc<Loaded> {
        #[cfg(test)]
        if PLANT_FIM_TO_CHAT.with(|c| c.get()) {
            return main.clone(); // bug plantado pelos testes: o pedido FIM vai para a sessão do chat
        }
        if !has_suffix {
            return main.clone();
        }
        let mut st = self.fim.state.lock().unwrap_or_else(|e| e.into_inner());
        if let FimState::Ready(f) = &*st {
            *self.fim.last_used.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
            return f.clone();
        }
        if matches!(&*st, FimState::Idle(_)) {
            if let FimState::Idle(job) = std::mem::replace(&mut *st, FimState::Loading) {
                drop(st);
                self.spawn_fim_load(job, self.epoch.load(Ordering::SeqCst), true);
            }
        }
        main.clone()
    }

    /// Carrega o modelo FIM numa thread à parte (o chat segue atendendo) e publica o resultado se o motor não mudou nesse meio tempo.
    fn spawn_fim_load(&self, job: FimJob, my_epoch: u64, watch_idle: bool) {
        let (slot, epoch) = (self.fim.clone(), self.epoch.clone());
        crate::fim::set_live(Some(crate::fim::Live { state: "loading", model: file_label(&job.path), plan: job.plan.clone(), ..Default::default() }));
        std::thread::spawn(move || finish_fim_load(&slot, &epoch, my_epoch, job, watch_idle));
    }
}

fn file_label(p: &std::path::Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

/// Corpo da carga do modelo FIM (CPU). Falha (arquivo, arquitetura, sem tokens FIM): volta para `Off` e avisa pela rota do plano.
fn finish_fim_load(slot: &Arc<FimSlot>, epoch: &Arc<AtomicU64>, my_epoch: u64, job: FimJob, watch_idle: bool) {
    let t0 = Instant::now();
    let res = load_fim(&job);
    if epoch.load(Ordering::SeqCst) != my_epoch {
        return; // o motor parou ou reiniciou enquanto carregava: descarta
    }
    let name = file_label(&job.path);
    match res {
        Ok(l) => {
            eprintln!("[native] dedicated autocomplete model loaded in {:.1}s: {name}", t0.elapsed().as_secs_f32());
            *slot.last_used.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
            *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Ready(Arc::new(l));
            crate::fim::set_live(Some(crate::fim::Live { state: "ready", model: name, plan: job.plan.clone(), ..Default::default() }));
            if watch_idle {
                // sob demanda: descarta depois de `ON_DEMAND_IDLE_SECS` sem pedido FIM e volta a esperar
                let (slot, epoch) = (slot.clone(), epoch.clone());
                std::thread::spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    if epoch.load(Ordering::SeqCst) != my_epoch {
                        return;
                    }
                    let idle = slot.last_used.lock().unwrap_or_else(|e| e.into_inner()).elapsed().as_secs();
                    if idle >= crate::fim::ON_DEMAND_IDLE_SECS {
                        *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Idle(FimJob { path: job.path.clone(), threads: job.threads, ctx: job.ctx, plan: job.plan.clone() });
                        crate::fim::set_live(Some(crate::fim::Live { state: "idle", model: file_label(&job.path), plan: job.plan.clone(), ..Default::default() }));
                        eprintln!("[native] autocomplete model dropped after being idle");
                        release_heap_after_unload();
                        return;
                    }
                });
            }
        }
        Err(e) => {
            eprintln!("[native] autocomplete model not loaded: {}", crate::errcode::english(&e));
            *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Off;
            crate::fim::set_live(Some(crate::fim::Live { state: "failed", note: fim_fallback_note(&e), model: name, plan: job.plan.clone() }));
        }
    }
}

/// `BURITI_NO_TRIM=1` turns the heap trim after an unload off (environment only, never from the web).
fn trim_disabled(var: Option<&str>) -> bool {
    var == Some("1")
}

/// Asks glibc to give the free heap pages back to the system (`malloc_trim(0)` walks every arena). glibc keeps freed memory
/// in its arenas and returns it to the system only from the top of a heap, so after a model is dropped the process can stay
/// large. `malloc_trim` lives in the libc that std already links: no dependency is added.
/// Returns whether glibc released anything; always false off Linux/glibc.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn malloc_trim_now() -> bool {
    extern "C" {
        fn malloc_trim(pad: usize) -> core::ffi::c_int;
    }
    // SAFETY: malloc_trim has no preconditions; it takes the arena locks itself.
    unsafe { malloc_trim(0) != 0 }
}
/// macOS has no `malloc_trim`: `malloc_zone_pressure_relief(NULL, 0)` (libSystem, already linked) asks every malloc zone to return its
/// free pages; it answers the bytes released. NOT run on a Mac yet (the first macOS CI run is the test, ROADMAP).
#[cfg(target_os = "macos")]
fn malloc_trim_now() -> bool {
    extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
    }
    // SAFETY: a null zone means "all zones" and 0 means "as much as possible"; the call takes the zone locks itself.
    let n = unsafe { malloc_zone_pressure_relief(core::ptr::null_mut(), 0) };
    eprintln!("[native] macOS: malloc_zone_pressure_relief released {} MiB", n >> 20);
    n > 0
}
#[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos")))]
fn malloc_trim_now() -> bool {
    false
}

/// Value in kB of a `Key:   123 kB` line of /proc/self/status.
fn status_kb(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':')?.trim().strip_suffix("kB")?.trim().parse().ok())
}

/// (RssAnon, RssFile) in MiB; None off Linux or when /proc is not readable.
#[cfg(target_os = "linux")]
fn resident_split_mib() -> Option<(u64, u64)> {
    let t = std::fs::read_to_string("/proc/self/status").ok()?;
    Some((status_kb(&t, "RssAnon")? / 1024, status_kb(&t, "RssFile")? / 1024))
}
#[cfg(not(target_os = "linux"))]
fn resident_split_mib() -> Option<(u64, u64)> {
    None
}

/// What malloc says on macOS: `(bytes in use, bytes held)` summed over every zone. A big "in use" after an unload is memory the program still
/// references; a big "held" with a small "in use" is memory malloc keeps for itself.
#[cfg(target_os = "macos")]
fn malloc_in_use() -> Option<(u64, u64)> {
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code)] // the layout needs all four
    struct MallocStatistics {
        blocks_in_use: core::ffi::c_uint,
        size_in_use: usize,
        max_size_in_use: usize,
        size_allocated: usize,
    }
    extern "C" {
        fn malloc_zone_statistics(zone: *mut core::ffi::c_void, stats: *mut MallocStatistics);
    }
    let mut s = MallocStatistics::default();
    // SAFETY: a null zone asks for the sum of all zones (malloc/malloc.h); the struct is the one of that header and is only written to.
    unsafe { malloc_zone_statistics(core::ptr::null_mut(), &mut s) };
    Some((s.size_in_use as u64, s.size_allocated as u64))
}
#[cfg(not(target_os = "macos"))]
fn malloc_in_use() -> Option<(u64, u64)> {
    None
}

/// The memory line of `BURITI_DIAG=1` (the step "memory" of the battery reads it out of the log of its child: keep the words).
fn memory_line(when: &str) -> Option<String> {
    let v = vm_info_now()?;
    let m = malloc_in_use().map_or(String::new(), |(u, a)| format!(", malloc in use {} MiB of {} MiB held", u >> 20, a >> 20));
    Some(format!("[native] memory {when}: {}{m}", v.describe()))
}

/// Called after a model is unloaded (stop, idle unload, swap): hands the free heap back to the system and, with
/// `BURITI_DIAG=1`, logs the resident memory split before and after.
fn release_heap_after_unload() {
    if plant_mem() == 2 {
        return;
    }
    #[cfg(test)]
    TRIM_LOG.with(|l| l.borrow_mut().push("trim"));
    let diag = std::env::var_os("BURITI_DIAG").is_some();
    let before = if diag { resident_split_mib() } else { None };
    let off = trim_disabled(std::env::var("BURITI_NO_TRIM").ok().as_deref());
    let trimmed = !off && malloc_trim_now();
    if diag {
        let fmt = |r: Option<(u64, u64)>| r.map_or("n/a".to_string(), |(a, f)| format!("anon {a} MiB + file {f} MiB"));
        let how = if off { "off by BURITI_NO_TRIM" } else if trimmed { "released memory" } else { "nothing released or not available" };
        eprintln!("[native] resident after unload: {} -> {} (malloc_trim: {how})", fmt(before), fmt(resident_split_mib()));
        if let Some(l) = memory_line("after unload") {
            eprintln!("{l}");
            // the system takes pages back with a delay: the same line again later
            let _ = std::thread::Builder::new().name("buriti-memory-line".into()).spawn(|| {
                std::thread::sleep(std::time::Duration::from_secs(25));
                if let Some(l) = memory_line("25 s after unload") {
                    eprintln!("{l}");
                }
            });
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only: the order of "free" and "trim" events of this thread.
    static TRIM_LOG: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// What macOS says about the process after an unload. `resident_size` (what `ps` and the soak report as RSS) still counts pages freed with
/// MADV_FREE or MADV_FREE_REUSABLE until the kernel needs them back; `phys_footprint` (the Activity Monitor number) does not. A big gap
/// means the "kept" memory is only not-yet-reclaimed pages, not a leak (A34-MEM-3; the reading is a hypothesis until a Mac run shows it).
#[derive(Debug, PartialEq, Eq)]
struct VmInfo {
    resident: u64,
    reusable: u64,
    footprint: u64,
}

impl VmInfo {
    fn describe(&self) -> String {
        let m = |b: u64| b >> 20;
        format!("macOS vm: resident {} MiB, reusable {} MiB, phys_footprint {} MiB", m(self.resident), m(self.reusable), m(self.footprint))
    }
}

/// Reads the fields of Apple's `task_vm_info` (flavor 22) out of the words the kernel filled in: resident_size at byte 16, reusable at 80
/// and phys_footprint at 144 (virtual_size u64, region_count i32, page_size i32, then u64 fields). `words` counts 8-byte words;
/// `None` when the kernel filled fewer than the 19 words that reach phys_footprint.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_vm_info(words: &[u64], filled_words: usize) -> Option<VmInfo> {
    if filled_words < 19 || words.len() < 19 {
        return None;
    }
    let (resident, reusable, footprint) = if plant_mem() == 3 { (words[3], words[11], words[17]) } else { (words[2], words[10], words[18]) };
    Some(VmInfo { resident, reusable, footprint })
}

#[cfg(target_os = "macos")]
fn vm_info_now() -> Option<VmInfo> {
    extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
    }
    const TASK_VM_INFO: i32 = 22;
    let mut buf = [0u64; 64];
    let mut count: u32 = (buf.len() * 2) as u32; // in 4-byte words (natural_t)
    // SAFETY: the buffer holds `count` 4-byte words; task_info writes at most that many and sets `count` to what it wrote.
    let kr = unsafe { task_info(mach_task_self_, TASK_VM_INFO, buf.as_mut_ptr() as *mut i32, &mut count) };
    if kr != 0 {
        return None;
    }
    parse_vm_info(&buf, count as usize / 2)
}
#[cfg(not(target_os = "macos"))]
fn vm_info_now() -> Option<VmInfo> {
    None
}

/// Aviso, com código (D83), de que o autocompletar ficou no modelo do chat; `why` pode ser um erro com código e é traduzido por dentro.
fn fim_fallback_note(why: &str) -> String {
    let en = crate::errcode::english(why);
    crate::errcode::coded("err_fim_fallback", &[why], format!("Autocomplete model not used ({}); the chat model serves both.", en.trim_end_matches('.')))
}

/// Carrega o modelo FIM: sempre na CPU (com o reempacotamento), com metade das threads do chat (os dois podem rodar ao mesmo tempo).
fn load_fim(job: &FimJob) -> Result<Loaded, String> {
    let model = Model::load(&job.path)?;
    if !model.tok.has_fim() {
        return Err("this model has no fill-in-the-middle (FIM) tokens; choose a code model such as Qwen2.5-Coder".into());
    }
    let ctx = job.ctx.min(model.cfg.n_ctx_train).max(256);
    let session = Arc::new(Mutex::new(model.new_session(ctx)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(job.threads.max(1)).build().map_err(|e| format!("pool de threads: {e}"))?;
    Ok(Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots: Default::default(), gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: None, _trim: Default::default() })
}

/// Decide o modo do FIM pela memória medida (função pura `fim::fim_plan`) e prepara o slot. Roda depois que o modelo do chat está
/// pronto, na thread da carga (o chat já atende). `vram_mb`: da mesma fonte do plano de GPU.
#[allow(clippy::too_many_arguments)]
fn setup_fim(slot: &Arc<FimSlot>, epoch: &Arc<AtomicU64>, my_epoch: u64, chat: &Loaded, chat_path: &std::path::Path, fim_cfg: &Result<Option<std::path::PathBuf>, String>, enabled: bool, ctx: usize, threads: usize, vram_mb: Option<u64>) {
    use crate::fim::{fim_plan, FimInput, FimMode, Live};
    let publish_off = |state: &'static str, note: String, model: String, plan: Option<serde_json::Value>| {
        *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Off;
        crate::fim::set_live(Some(Live { state, note, model, plan }));
    };
    let path = match fim_cfg {
        Err(e) => return publish_off("failed", fim_fallback_note(e), String::new(), None),
        Ok(p) => p.clone(),
    };
    let same_file = path.as_ref().is_some_and(|p| p == chat_path || matches!((std::fs::canonicalize(p), std::fs::canonicalize(chat_path)), (Ok(a), Ok(b)) if a == b));
    let path = if same_file { None } else { path };
    let (ram_total_mb, ram_available_mb) = crate::embeddings::measure_ram();
    let input = FimInput {
        ram_total_mb,
        ram_available_mb,
        vram_mb,
        chat_on_gpu: chat.gpu.is_some() && gpu_run::split_of(chat.gpu.as_ref()).is_none(), // a divided model still takes RAM: the plan counts it as on the CPU
        chat_bytes: crate::hfmodel::folder::bytes_of(chat_path),
        fim_bytes: path.as_ref().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()),
        ctx: ctx as u32,
        enabled,
    };
    let plan = fim_plan(&input);
    eprintln!("[native] autocomplete plan: {} ({}), {} MiB left", plan.mode.name(), plan.reason_code, plan.free_mb);
    let pj = Some(plan.to_json());
    let model = path.as_ref().map(|p| file_label(p)).unwrap_or_default();
    let Some(path) = path.filter(|_| plan.mode != FimMode::Shared) else {
        return publish_off("off", String::new(), model, pj);
    };
    let job = FimJob { path, threads: threads.div_ceil(2), ctx, plan: pj.clone() };
    if plan.mode == FimMode::DedicatedOnDemand {
        *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Idle(job);
        crate::fim::set_live(Some(Live { state: "idle", model, plan: pj, ..Default::default() }));
        return;
    }
    *slot.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Loading;
    crate::fim::set_live(Some(Live { state: "loading", model, plan: pj.clone(), ..Default::default() }));
    finish_fim_load(slot, epoch, my_epoch, job, false);
}

impl NativeEngine {
    /// One chat answer, or a transcription when `asr` carries its (optional) language.
    async fn answer(&self, mut req: ChatRequest, asr: Option<Option<String>>) -> Result<ByteStream, String> {
        let loaded = self.ready()?;
        let adapters = lora_pool::choose(&loaded, req.sampling.adapters.take()).await?;
        // A21: gpt-oss only: the request's effort, else the setting (read now, so a change in Settings counts at once); other models are untouched
        if loaded.model.tok.harmony_ids().is_some() {
            req.sampling.reasoning_effort = crate::reasoning_effort::effective(req.sampling.reasoning_effort.as_deref(), &self.paths.load_settings().reasoning_effort);
        } else if loaded.model.tok.reads_effort() && req.sampling.reasoning_effort.is_none() {
            // a77: K2-Horizon reads the effort too, and its template's own default is high: the setting is sent only when the owner moved it away from
            // its own default (medium), so an untouched program asks what llama.cpp asks; a request that names an effort is kept as it came
            req.sampling.reasoning_effort = Some(self.paths.load_settings().reasoning_effort).filter(|e| e != "medium");
        }
        let (tx, rx) = mpsc::channel::<Bytes>(64);
        // saved conversation state (A28): only for a web chat request that carries its conversation id
        let conv = crate::convstate::ticket_here().zip(loaded.identity.clone()).map(|(t, id)| Arc::new(crate::convstate::Active::new(t, id)));
        tokio::task::spawn_blocking(move || {
            // one generator per slot (each slot keeps its KV cache between the turns of a conversation); one slot = one at a time
            let gpu = loaded.gpu.as_ref().filter(|_| !matches!(adapters, Some(Some(_)))); // adapters run on the CPU
            loaded.with_slot(&slots::with_set(slots::chat_key(&req.messages), lora_pool::slot_set(&adapters)), &tx, |sess, pool| {
                sess.expert_card = loaded.expert_split.as_ref().filter(|_| !matches!(adapters, Some(Some(_)))).and_then(|s| s.for_request()); // a72
                sess.set_adapters(adapters);
                pool.install(|| {
                    let _draft = draft::enter(loaded.draft.clone()); // the draft model of this engine for the requests run on this thread
                    let _conv = crate::convstate::enter(conv);
                    let _think = think_limit::enter(Some(think_limit::Ask { limit: req.sampling.think_limit.map(|n| n as usize), now: req.sampling.answer_now.clone() }));
                    // saída restrita (D82): a máscara de tokens sai da gramática e da trie do vocabulário
                    let constraint = match &req.constraint {
                        None => None,
                        Some(g) => match crate::grammar::Constraint::new(g.clone(), loaded.trie(), loaded.model.tok.eos.clone()) {
                            Ok(c) => Some(c),
                            Err(e) => {
                                let _ = tx.blocking_send(sse_usage(Kind::Chat, &format!("[{e}]"), Some("stop"), Some((0, 0))));
                                return;
                            }
                        },
                    };
                    if req.audios.is_empty() {
                        generate(&loaded.model, loaded.vision.as_ref(), gpu, sess, &req, &tx, constraint)
                    } else if let (false, Some(a), Some(vision::Tower::G4(v, _))) = (req.images.is_empty(), loaded.g4audio.as_ref(), loaded.vision.as_ref()) {
                        gemma4_mix::generate(&loaded.model, &gemma4_mix::Towers { v, a }, gpu, sess, &req, &tx, constraint)
                    } else if let Some(g4a) = loaded.g4audio.as_ref() {
                        audio::g4::generate(&loaded.model, g4a, gpu, sess, &req, asr.as_ref(), &tx, constraint)
                    } else {
                        generate_audio(&loaded.model, loaded.audio.as_ref().map(|(m, _, p)| (m, *p)), gpu, sess, &req, asr.as_ref(), &tx, constraint)
                    }
                })
            });
            if let Some(s) = &loaded.expert_split {
                s.after_answer(); // a72: the counts for the next load
            }
            let _ = tx.blocking_send(Bytes::from_static(b"data: [DONE]\n\n"));
        });
        Ok(receiver_stream(rx))
    }
}

#[async_trait]
impl Engine for NativeEngine {
    fn name(&self) -> &'static str {
        "Buriti (own engine)"
    }

    fn supports_constraint(&self) -> bool {
        true
    }

    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.stop().await;
        crate::hfmodel::gate::check_engine_start(s, "native", &self.paths)?; // MLX/HF: macOS gate
        let soft = crate::health::gentle::apply(s); // the gentle mode: half of the threads
        let s = &*soft;
        let path = s.model_file(&self.paths)?;
        // a split model (`name-00001-of-0000N.gguf`): the reader (`gguf_split.rs`) opens every shard and says which one is missing
        let threads_auto = s.threads == 0;
        let threads = if s.threads > 0 {
            s.threads as usize
        } else {
            threadtune::auto_threads() // one per logical processor, or the autotuned count with BURITI_AUTOTUNE_THREADS=1
        };
        let want_ctx = s.ctx_size as usize;
        chat_generic::set_forced(s.chat_template == "generic"); // A35-DECIDE (a named model's template choice)
        // onde calcular (D69): só consulta as GPUs (num processo filho, para um driver que trava não derrubar o servidor) se não for "cpu"
        // images and audio only work on the CPU, so "auto" must not move such a model to the GPU and lose them
        let (mode, device) = (effective_processor(&s.processor, projector_of(&path).is_file()), s.gpu_device.clone());
        let mode = crate::hfmodel::gate::processor_for(&path, mode); // MLX/HF folders: CPU only
        // LoRA adapters (D127) run on the CPU only: with any adapter in use the model computes on the CPU, even if a GPU was chosen
        let lora_entries: Vec<(std::path::PathBuf, f32)> = s.lora.iter().filter(|e| e.scale > 0.0).map(|e| (std::path::PathBuf::from(&e.path), e.scale)).collect();
        let lora_cpu = !lora_entries.is_empty() && mode != "cpu";
        let mode = if lora_entries.is_empty() { mode } else { "cpu".to_string() };
        // modelo FIM dedicado (D78): resolvido aqui; um arquivo ruim não impede o motor de subir (o chat segue, em modo compartilhado)
        let fim_cfg = s.fim_file(&self.paths);
        let fim_enabled = s.fim_mode != "off";
        let fim_slot = self.fim.clone();
        crate::fim::set_live(None);
        // requests at the same time (D92): the pure plan decides, once the model says what its KV cache costs
        let (parallel, fim_reserve) = (s.parallel.clone(), crate::parallel::fim_reserve_mb(s, &self.paths) + crate::parallel::draft_reserve_mb(s));
        // draft model of speculative decoding (draft.rs): resolved here; a bad file never stops the chat model, it only leaves a note
        let draft_cfg = s.draft_file();
        let spec_setting_on = spec::setting_is_on(&s.speculative);
        let audio_detail = s.audio_detail.clone();
        let kv_type = s.kv_type.clone();
        spec::set_enabled(spec::setting_is_on(&s.speculative));
        model::layer_stream::set_setting(&s.stream_layers); // P12: read when the model loads
        let plan = if mode == "cpu" { None } else { Some(gpu_plan().await) };
        let gpu_layers = s.native_gpu_layers as usize; // a68: 0 = automatic
        let my_epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        *self.state.lock().unwrap() = State::Loading;

        let (state, epoch) = (self.state.clone(), self.epoch.clone());
        let prefix_dir = self.paths.home.join("prefix-cache"); // D272
        tokio::task::spawn_blocking(move || {
            let t0 = Instant::now();
            let (ram_total_mb, ram_available_mb) = crate::embeddings::measure_ram(); // before the model takes its share
            let mut slot_plan = None;
            let res = (|| -> Result<Loaded, String> {
                // com a GPU em jogo o reempacotamento da CPU não é necessário (e duplicaria os pesos na RAM): carrega sem ele e só refaz
                // com ele se a CPU for a escolhida
                let (seen, mine) = (epoch.clone(), my_epoch);
                readahead::before_load(&path, move || seen.load(Ordering::SeqCst) == mine);
                let model = if mode == "cpu" { Model::load(&path)? } else { Model::load_with(&path, false)? };
                let ctx = want_ctx.min(model.cfg.n_ctx_train).max(256);
                let (gpu, note) = pick_backend(&model, &path, ctx, &mode, &device, gpu_layers, plan.as_ref());
                // divided (a68): the CPU half is loaded again with its layers repacked; the pages of the first mapping, read for the upload, go with it
                let split = gpu_run::split_of(gpu.as_ref());
                let mut model = if let Some(from) = split {
                    drop(model);
                    Model::load_tail(&path, from)?
                } else if gpu.is_none() && mode != "cpu" {
                    Model::load(&path)?
                } else {
                    model
                };
                let mut note = note;
                if !lora_entries.is_empty() {
                    // the adapters are read and checked here, once; the files are not kept open or mapped
                    let skipped = if projector_of(&path).is_file() {
                        let why = crate::errcode::coded("err_lora_multimodal", &[], "LoRA adapters are not applied to models with image or audio input.");
                        lora_entries.iter().map(|(p, _)| (p.clone(), why.clone())).collect()
                    } else {
                        model.attach_lora(&lora_entries)
                    };
                    for (p, why) in &skipped {
                        eprintln!("[native] adapter {} not applied: {}", p.display(), crate::errcode::english(why));
                    }
                    let applied: Vec<String> = lora_entries.iter().filter(|(p, _)| !skipped.iter().any(|(q, _)| q == p)).map(|(p, _)| p.display().to_string()).collect();
                    if !skipped.is_empty() {
                        let n = skipped.len().to_string();
                        note = crate::errcode::coded("err_lora_skipped", &[&n], format!("{n} adapter(s) were not applied because they do not fit this model; see the LoRA adapters card in Models."));
                    } else if lora_cpu {
                        note = crate::errcode::coded("err_lora_cpu_only", &[], "LoRA adapters run only on the CPU; the model is computing on the CPU.");
                    }
                    eprintln!("[native] LoRA adapters in use: {} ({:.1} MB of memory)", applied.len(), model.lora_memory_bytes() as f64 / 1e6);
                    lora::set_live(Some(lora::Live { engine: "native", applied }));
                } else {
                    lora::set_live(None);
                }
                // a torre de visão roda na CPU e injeta vetores no forward da CPU: com a GPU ativa as imagens não são oferecidas (tarefa G11)
                let vision = if gpu.is_some() { None } else { load_vision(&path, &model, ctx, threads) };
                // the audio encoder feeds the CPU forward pass too (D100)
                let pooling = audio_pooling(&audio_detail, ctx, ram_total_mb);
                let audio = if gpu.is_some() { None } else { load_audio(&path, &model).map(|(m, languages)| (m, languages, pooling)) };
                let g4audio = if gpu.is_some() { None } else { audio::g4::load(&path, &model.tok, model.cfg.n_embd) };
                // KV cache type (Settings `kv_type`): the main model's sessions only (the FIM, embedding and rerank models keep f16)
                let kv_blocks_on = model.set_kv_type(&kv_type);
                let (kv_wanted, kv_kind) = (kvq4::KvKind::parse(&kv_type).name(), model.kv_kind());
                if kv_blocks_on {
                    let (bits, rot) = if kv_wanted == "q8_0" { ("8", "") } else { ("4", if kv_kind == (kvq4::KvKind::Q4 { rot: true }) { ", rotated" } else { ", not rotated" }) };
                    eprintln!("[native] KV cache: {bits}-bit blocks ({kv_wanted}{rot})");
                } else if kv_wanted != "f16" {
                    eprintln!("[native] KV cache: this model cannot use {kv_wanted}; keeping f16");
                }
                let mut session = model.new_session(ctx);
                if let Some(from) = split {
                    session.drop_kv_below(from); // the KV cache of those layers is in video memory
                }
                let session = Arc::new(Mutex::new(session));
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|e| format!("pool de threads: {e}"))?;
                // a processor with two kinds of cores: the model itself says whether the slow ones help
                let (pool, threads) = if threads_auto && gpu.is_none() { threadtune::settle(&model, pool, threads) } else { (pool, threads) };
                // macOS on Apple Silicon (a72): how this model reads its prompts on this Mac, tried once per model file and chip; nothing elsewhere
                model::macauto::settle(model::macauto::Ask { model: &model, pool: &pool, threads, ctx, on_cpu: gpu.is_none(), identity: crate::convstate::model_identity(&path).as_deref(), dir: prefix_dir.with_file_name("mac-read") });
                // the draft model (own session, CPU, text only); the chat model is already usable without it
                let mut draft = None;
                let draft_why = match &draft_cfg {
                    Ok(None) => None,
                    Err(e) => Some(e.clone()),
                    // a Gemma 4 assistant (MTP) file serves the Gemma 4 chat model, which has no other speculative path (a20)
                    Ok(Some(p)) => match draft::skip_reason(gpu.is_some(), model.spec_supported() || (model.is_g4() && draft::DraftModel::is_mtp_file(p)), spec_setting_on) {
                        Some(why) => Some(why.to_string()),
                        None => match draft::DraftModel::load_any(p, &path, &model, ctx) {
                            Ok(d) => {
                                eprintln!("[native] draft model loaded: {}", file_label(p));
                                draft = Some(Arc::new(d));
                                None
                            }
                            Err(e) => Some(e),
                        },
                    },
                };
                if let Some(why) = draft_why {
                    eprintln!("[native] draft model not used: {why}");
                    if note.is_empty() {
                        note = crate::errcode::coded("err_draft_skipped", &[&why], format!("Draft model not used ({why})."));
                    }
                }
                let gpus = &plan; // the adapters: the name is taken by the slots from here on
                let plan = crate::parallel::slots_plan(&crate::parallel::SlotsInput {
                    setting: &parallel,
                    ram_total_mb,
                    ram_available_mb,
                    model_bytes: crate::hfmodel::folder::bytes_of(&path),
                    kv_bytes_per_token: kv_kind.plan_bytes((model.cfg.n_layer * model.cfg.n_kv * model.cfg.head_dim * 4) as u64),
                    ctx: ctx as u32,
                    cpu_threads: threads,
                    gpu: if gpu.is_some() { crate::parallel::Gpu::Own } else { crate::parallel::Gpu::None },
                    reserved_mb: fim_reserve + model.lora_memory_bytes().div_ceil(1 << 20),
                });
                model::qwen35::set_parallel_hint(plan.slots as usize);
                let slots = slots::Slots::new(&model, &session, ctx, threads, plan.slots)?;
                eprintln!("[native] requests at once: {} ({}), {} MiB per extra slot", slots.count(), plan.reason_code, plan.per_slot_mb);
                slot_plan = Some(crate::parallel::Live { engine: "native", setting: parallel.clone(), ctx: want_ctx as u32, model: file_label(&path), plan });
                let identity = crate::convstate::model_identity(&path);
                // a72: experts of a mixture on the card while the processor computes the others; one check when it is off
                let expert_split = expert_start::open(expert_start::Ask {
                    model: &model,
                    mode: &mode,
                    device: &device,
                    plan: gpus.as_ref(),
                    pool: &pool,
                    identity: identity.as_deref(),
                    dir: prefix_dir.with_file_name("expert-use"),
                    busy: if gpu.is_some() { Some("a model that is on the GPU") } else if vision.is_some() || audio.is_some() || g4audio.is_some() { Some("images or audio") } else if draft.is_some() { Some("a draft model") } else { None },
                });
                Ok(Loaded { model, vision, audio, g4audio, session, pool, slots, gpu, note, trie: Default::default(), draft, identity, adapters: Default::default(), expert_split, _trim: Default::default() })
            })();
            if epoch.load(Ordering::SeqCst) == my_epoch {
                // a75: the number of threads the loaded model really has (the choice on two kinds of cores is made during the load)
                if let Ok(l) = &res {
                    eprintln!("[native] model loaded in {:.1}s ({} threads)", t0.elapsed().as_secs_f32(), l.pool.current_num_threads());
                }
                match res {
                    Ok(l) => {
                        let l = Arc::new(l);
                        *state.lock().unwrap() = State::Ready(l.clone());
                        crate::parallel::set_live(slot_plan);
                        slots::watch_idle(&l);
                        warm::spawn(l.clone(), epoch.clone(), my_epoch, Some(prefix_cache::PrefixSite { model_file: path.clone(), dir: prefix_dir.clone() })); // D269: a long fixed chat prefix is computed while the user opens the chat
                        // o chat já atende; o modelo FIM (se o plano de memória o permitir) carrega agora, nesta mesma thread
                        let vram = plan.as_ref().and_then(|p| {
                            let name = crate::fim::gpu_name_from_status(Some(&l.note))?;
                            p.infos.iter().find(|i| crate::gpu::same_gpu(&i.name, &name)).and_then(|i| i.vram_mb)
                        });
                        setup_fim(&fim_slot, &epoch, my_epoch, &l, &path, &fim_cfg, fim_enabled, want_ctx, threads, vram);
                    }
                    Err(e) => *state.lock().unwrap() = State::Error(e),
                }
            }
        });
        Ok(())
    }

    async fn stop(&self) {
        crate::pipeline_run::stop_active().await; // a model split between computers ends with the engine (a23)
        self.epoch.fetch_add(1, Ordering::SeqCst);
        // The old model is dropped AFTER the lock is released: dropping a GPU model can take minutes or hang in the driver (D229, agent s3),
        // and `status()` takes the same lock, so dropping under it froze the status route and everything that reads the engine state.
        let old = std::mem::replace(&mut *self.state.lock().unwrap(), State::Stopped);
        drop(old);
        #[cfg(feature = "gpu")]
        crate::gpu::device::flush_shared(); // the model's GPU buffers are gone; the shared device itself is never dropped (D234)
        *self.fim.state.lock().unwrap_or_else(|e| e.into_inner()) = FimState::Off; // descarrega o modelo FIM (quem ainda o usa segura o Arc até acabar)
        crate::fim::set_live(None);
        crate::parallel::clear_live("native");
        lora::set_live(None);
        // the weights, the repacked copies and the KV caches have just been dropped (unless a request still holds the model)
        release_heap_after_unload();
    }

    async fn status(&self) -> EngineStatus {
        if let Some(s) = crate::pipeline_run::active() {
            let broken = s.broken();
            return EngineStatus { state: if broken.is_some() { "error" } else { "ready" }, message: broken };
        }
        match &*self.state.lock().unwrap() {
            State::Stopped => EngineStatus { state: "stopped", message: None },
            State::Loading => EngineStatus { state: "starting", message: None },
            State::Ready(l) => EngineStatus { state: "ready", message: if l.note.is_empty() { None } else { Some(l.note.clone()) } },
            State::Error(e) => EngineStatus { state: "error", message: Some(e.clone()) },
        }
    }

    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        if let Some(s) = crate::pipeline_run::active() {
            if req.sampling.adapters.as_ref().is_some_and(|a| a.iter().any(|p| p.scale > 0.0)) {
                return Err(format!("{} {}", engine::BAD_REQUEST, crate::errcode::coded("err_adapter_machines", &[], "A model divided between computers does not use adapters.")));
            }
            return split_chat::answer(s, req); // the model is split between computers (a23)
        }
        expert_load::begin_answer(); // DS-6: a new answer starts the expert counts again (one atomic load when the counter is off)
        self.answer(req, None).await
    }

    /// With the model's own transcription prompt: asked in a chat, Voxtral tends to answer what it hears.
    async fn transcribe(&self, job: crate::engine::TranscribeJob) -> Result<ByteStream, String> {
        let language = job.language.clone();
        self.answer(job.into_chat(), Some(language)).await
    }

    /// Embeddings com o modelo já carregado (D77). Sessão própria (não toca no KV cache do chat); roda no pool do motor.
    async fn embed(&self, job: crate::embeddings::EmbedJob) -> Result<crate::embeddings::EmbedOutput, String> {
        let loaded = self.ready()?;
        tokio::task::spawn_blocking(move || loaded.pool.install(|| crate::embeddings::embed_job(&loaded.model, &job))).await.map_err(|e| format!("embeddings: {e}"))?
    }

    fn tool_support(&self) -> crate::tools::ToolSupport {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.model.tok.tool_support(),
            _ => crate::tools::ToolSupport::No("No model is loaded in the own engine.".into()),
        }
    }

    fn typed_translation(&self) -> bool {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.model.tok.typed_translation(),
            _ => false,
        }
    }

    fn count_prompt_tokens(&self, messages: &[ChatMsg], thinking: bool) -> Option<usize> {
        let loaded = match &*self.state.lock().unwrap() {
            State::Ready(l) => l.clone(),
            _ => return None,
        };
        Some(loaded.model.tok.chat_prompt_think(messages, None, thinking).len())
    }

    fn thinking_switch(&self) -> bool {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.model.tok.thinking_switch(),
            _ => false,
        }
    }

    fn thinking_default(&self) -> bool {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.model.tok.thinking_default(),
            _ => true,
        }
    }

    fn thinking_limit(&self) -> bool {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.model.tok.can_think(),
            _ => false,
        }
    }

    fn audio(&self) -> Option<crate::audio::AudioCaps> {
        match &*self.state.lock().unwrap() {
            State::Ready(l) if l.g4audio.is_some() => l.g4audio.as_ref().map(audio::g4::caps),
            State::Ready(l) => l.audio.as_ref().map(|(m, languages, pooling)| crate::audio::AudioCaps {
                chunk_seconds: crate::audio::CHUNK_SECONDS,
                tokens_per_chunk: audio::encoder::tokens_per_chunk(m, *pooling) as u32,
                languages: languages.clone(),
            }),
            _ => None,
        }
    }

    fn vision(&self) -> Option<crate::image::VisionCaps> {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => l.vision.as_ref().map(vision_caps),
            _ => None,
        }
    }

    async fn complete(&self, mut req: CompletionRequest) -> Result<ByteStream, String> {
        let main = self.ready()?;
        // pedido FIM (com `suffix`): vai para o modelo dedicado, com sessão e KV cache próprios, se ele estiver pronto (D78)
        // (a request that names adapters means the main model: they were made for it)
        let loaded = self.route(&main, req.suffix.is_some() && req.sampling.adapters.is_none());
        if req.suffix.is_some() && !loaded.model.tok.has_fim() {
            return Err(format!("{} this model has no fill-in-the-middle (FIM) tokens; use a code model such as Qwen2.5-Coder, or send the request without `suffix`.", engine::BAD_REQUEST));
        }
        let adapters = lora_pool::choose(&loaded, req.sampling.adapters.take()).await?;
        let (tx, rx) = mpsc::channel::<Bytes>(64);
        tokio::task::spawn_blocking(move || {
            let key = slots::with_set(slots::text_key(&req.prompt, req.suffix.is_some()), lora_pool::slot_set(&adapters));
            let gpu = loaded.gpu.as_ref().filter(|_| !matches!(adapters, Some(Some(_)))); // adapters run on the CPU
            loaded.with_slot(&key, &tx, |sess, pool| {
                sess.expert_card = loaded.expert_split.as_ref().filter(|_| !matches!(adapters, Some(Some(_)))).and_then(|s| s.for_request()); // a72
                sess.set_adapters(adapters);
                pool.install(|| {
                    let _draft = draft::enter(loaded.draft.clone());
                    complete(&loaded.model, gpu, sess, &req, &tx)
                })
            });
            if let Some(s) = &loaded.expert_split {
                s.after_answer(); // a72: the counts for the next load
            }
            let _ = tx.blocking_send(Bytes::from_static(b"data: [DONE]\n\n"));
        });
        Ok(receiver_stream(rx))
    }
}

/// A "fila" do motor: cada pedido ocupa uma thread bloqueante que espera aqui a sessão (o KV cache é único), então os
/// pedidos rodam um por vez. Quando a vez chega, se o cliente já saiu (o editor cancela a cada tecla e fecha a conexão,
/// o que derruba o receptor do canal), o pedido é DESCARTADO sem tokenizar nem calcular o prefill: devolve `None` e
/// `f` nunca roda. (A cobertura durante o prefill e a geração fica em `run`, que confere o canal entre os lotes.)
fn with_session<S, R>(session: &Mutex<S>, tx: &mpsc::Sender<Bytes>, f: impl FnOnce(&mut S) -> R) -> Option<R> {
    let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
    if tx.is_closed() {
        return None;
    }
    let sess: &mut S = &mut guard; // o guard não é Send; a referência &mut é
    Some(f(sess))
}

/// As GPUs que a descoberta isolada achou e a memória de cada uma (D69). Vazio sem a feature `gpu`.
struct GpuPlan {
    adapters: Vec<crate::gpu::discovery::AdapterReport>,
    infos: Vec<crate::gpu::GpuInfo>,
}

async fn gpu_plan() -> GpuPlan {
    let d = crate::gpu::discover_isolated().await;
    let legacy = crate::gpu::detect().await;
    GpuPlan { adapters: d.adapters.clone(), infos: crate::gpu::merge(legacy, d) }
}

/// Decide e prepara o backend de GPU: `(Some(gpu), aviso)` ou `(None, aviso)`. Qualquer falha cai na CPU com o motivo no aviso.
/// Os avisos são erros com código (`errcode`, D83): a interface os traduz pelo código.
#[cfg(feature = "gpu")]
fn pick_backend(model: &Model, path: &std::path::Path, ctx: usize, mode: &str, device: &str, wanted: usize, plan: Option<&GpuPlan>) -> (Option<Gpu>, String) {
    use crate::gpu::choose::{choose_split, need_bytes, CpuReason, Plan};
    let Some(plan) = plan else { return (None, String::new()) };
    let weights = crate::hfmodel::folder::bytes_of(path);
    let need = need_bytes(weights, model.cfg.n_layer, model.cfg.n_kv * model.cfg.head_dim, ctx);
    let memory = |a: &crate::gpu::discovery::AdapterReport| plan.infos.iter().find(|i| crate::gpu::same_gpu(&i.name, &a.name)).and_then(|i| i.vram_mb);
    let off = |why: &str| crate::errcode::coded("err_gpu_off", &[why], format!("GPU not used ({}); computing on the CPU.", crate::errcode::english(why)));
    // a68: a model that does not fit whole can have its first layers on the GPU, when this model can be divided
    let t_cap = 64.min(ctx);
    let costs = match model.split_support() {
        Ok(()) if model::gpu_split::enabled() && (wanted > 0 || model::gpu_split::automatic()) => Some(model.layer_costs(ctx, t_cap)),
        Ok(()) => None,
        Err(e) => {
            if wanted > 0 && mode != "cpu" {
                eprintln!("[native] layers on the GPU: {wanted} asked for, but this model cannot be divided: {}", crate::errcode::english(&e));
            }
            None
        }
    };
    let choice = choose_split(mode, device, &plan.adapters, &memory, need, wanted, costs.as_ref());
    let layers = match &choice {
        Plan::Split { layers, .. } => Some(*layers),
        _ => None,
    };
    match choice {
        Plan::Cpu(CpuReason::DoesNotFit) => (None, crate::errcode::coded("err_gpu_nofit", &[], "The model does not fit in the GPU memory; computing on the CPU.")),
        // a real adapter that automatic mode leaves alone is said (mC); "no GPU at all" stays silent
        Plan::Cpu(CpuReason::NotDiscrete) if mode == "auto" => (None, crate::errcode::coded("err_gpu_auto_integrated", &[], "Computing on the CPU: the chosen GPU is an integrated one, which automatic mode does not use. Choose GPU in Settings to try it.")),
        Plan::Cpu(CpuReason::UnknownMemory) if mode == "auto" => (None, crate::errcode::coded("err_gpu_auto_nomem", &[], "Computing on the CPU: the video memory of the GPU is unknown, so automatic mode does not use it. Choose GPU in Settings to try it.")),
        // no modo automático a ausência de uma GPU adequada é o caso comum e não merece aviso
        Plan::Cpu(r) if mode == "auto" || r == CpuReason::Requested => {
            let _ = r;
            (None, String::new())
        }
        Plan::Cpu(CpuReason::SoftwareOnly) => (None, off(&crate::errcode::coded("err_gpu_sw_only", &[], "only a software renderer was found"))),
        Plan::Cpu(_) => (None, off(&crate::errcode::coded("err_gpu_none", &[], "no GPU was found"))),
        Plan::Whole { index, name } | Plan::Split { index, name, .. } => {
            // a verificação roda num processo filho: o driver da Intel HD 620 em Vulkan, por exemplo, derruba o processo ao abrir o dispositivo (D64)
            let probe = tokio::runtime::Handle::current().block_on(crate::gpu::probe_isolated(&index.to_string(), std::time::Duration::from_secs(45)));
            if let Err(e) = probe {
                eprintln!("[native] GPU {name}: the check failed: {e}");
                return (None, off(&e));
            }
            let sel = crate::gpu::select::AdapterSelector::Index(index);
            let opened = match layers {
                Some(n) => crate::gpu::model::GpuModel::open_layers(model, &sel, ctx, n),
                None => crate::gpu::model::GpuModel::open(model, &sel, ctx),
            };
            let opened = opened.and_then(|mut g| {
                g.enable_prefill(t_cap)?;
                Ok(g)
            });
            match opened {
                Ok(g) if g.split_at().is_some() => {
                    let (on, all) = (g.split_at().unwrap_or(0).to_string(), model.cfg.n_layer.to_string());
                    eprintln!("[native] computing on the GPU: {name}, {on} of {all} layers ({:.0} MiB of weights, {:.0} MiB of KV cache); the other layers on the CPU", g.weight_bytes as f64 / 1048576.0, g.kv_bytes as f64 / 1048576.0);
                    let note = crate::errcode::coded("err_gpu_split", &[&name, &on, &all], format!("Computing on the GPU ({name}) and on the CPU: {on} of {all} layers on the GPU."));
                    (Some(g), note)
                }
                Ok(g) => {
                    eprintln!("[native] computing on the GPU: {name} ({:.0} MiB of weights)", g.weight_bytes as f64 / 1048576.0);
                    (Some(g), crate::errcode::coded("err_gpu_on", &[&name], format!("Computing on the GPU: {name}.")))
                }
                Err(e) => {
                    eprintln!("[native] GPU {name}: failed to load the model: {e}");
                    (None, off(&e))
                }
            }
        }
    }
}

#[cfg(not(feature = "gpu"))]
fn pick_backend(_model: &Model, _path: &std::path::Path, _ctx: usize, _mode: &str, _device: &str, _wanted: usize, _plan: Option<&GpuPlan>) -> (Option<Gpu>, String) {
    (None, String::new())
}

impl NativeEngine {
    fn ready(&self) -> Result<Arc<Loaded>, String> {
        match &*self.state.lock().unwrap() {
            State::Ready(l) => Ok(l.clone()),
            _ => Err(crate::errcode::coded("err_engine_not_ready", &[], "The engine is not ready.")),
        }
    }
}

fn receiver_stream(rx: mpsc::Receiver<Bytes>) -> ByteStream {
    Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|b| (Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(b), rx))
    }))
}

// ------------------------------------------------------------------ geração

/// Formato dos blocos SSE: chat (`delta.content`) ou texto cru (`text`).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Text,
}

#[cfg_attr(not(test), allow(dead_code))] // `run` sends through `sse_logprobs` since D91
fn sse(kind: Kind, text: &str, finish: Option<&str>) -> Bytes {
    sse_usage(kind, text, finish, None)
}

/// A chat block that carries thinking text (`delta.reasoning_content`, the field llama.cpp uses; `openai.rs` forwards it).
fn sse_reasoning(text: &str) -> Bytes {
    let chunk = json!({ "object": "chat.completion.chunk", "choices": [{ "index": 0, "delta": { "reasoning_content": text }, "finish_reason": null }] });
    Bytes::from(format!("data: {chunk}\n\n"))
}

/// A block with the `logprobs` of the tokens it completes (D91), already in the shape of the endpoint.
fn sse_logprobs(kind: Kind, text: &str, finish: Option<&str>, usage: Option<(usize, usize)>, logprobs: Option<serde_json::Value>) -> Bytes {
    let mut chunk = chunk_json(kind, text, finish, usage);
    if let Some(l) = logprobs {
        chunk["choices"][0]["logprobs"] = l;
    }
    Bytes::from(format!("data: {chunk}\n\n"))
}

/// Tests only: the final block of the stream carries `usage.prompt_tokens_details.cached_tokens` (A44), which is DIFFERENT for a reused and for a fresh
/// run by design; the tests that compare what a reused run sends with what a fresh run sends compare the text with that number set to 0.
#[cfg(test)]
pub(crate) fn norm_cached(s: String) -> String {
    let key = "\"cached_tokens\":";
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find(key) {
        out.push_str(&rest[..i + key.len()]);
        rest = &rest[i + key.len()..];
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        out.push('0');
        rest = &rest[n..];
    }
    out.push_str(rest);
    out
}

/// The last block of a finished answer: `sse_logprobs` plus `usage.prompt_tokens_details.cached_tokens` (A44), the prompt tokens that
/// were reused instead of computed. Never above the prompt size; 0 when nothing was reused.
fn sse_final(kind: Kind, finish: &str, prompt: usize, generated: usize, reused: usize, logprobs: Option<serde_json::Value>) -> Bytes {
    let mut chunk = chunk_json(kind, "", Some(finish), Some((prompt, generated)));
    chunk["usage"]["prompt_tokens_details"] = json!({ "cached_tokens": reused.min(prompt) });
    if let Some(l) = logprobs {
        chunk["choices"][0]["logprobs"] = l;
    }
    Bytes::from(format!("data: {chunk}\n\n"))
}

/// Como `sse`, com a contagem de tokens `(do prompt, gerados)` no campo extra `usage` (só no bloco final):
/// `openai.rs` a lê e decide se a repassa (`stream_options.include_usage`) ou a soma na resposta única.
fn sse_usage(kind: Kind, text: &str, finish: Option<&str>, usage: Option<(usize, usize)>) -> Bytes {
    Bytes::from(format!("data: {}\n\n", chunk_json(kind, text, finish, usage)))
}

fn chunk_json(kind: Kind, text: &str, finish: Option<&str>, usage: Option<(usize, usize)>) -> serde_json::Value {
    let mut chunk = match kind {
        Kind::Chat => json!({ "object": "chat.completion.chunk",
            "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] }),
        Kind::Text => json!({ "object": "text_completion",
            "choices": [{ "index": 0, "text": text, "finish_reason": finish }] }),
    };
    if let Some((p, c)) = usage {
        chunk["usage"] = json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c });
    }
    chunk
}

/// A message the user must read that travels inside the chat stream (D83): the text delta is the English message in brackets, for
/// any client of the API, and the chunk also carries `buriti_error` ({code, args, en}), which the web UI translates into the language
/// the user chose (the UI shows the translation instead of the delta). Same as `sse_usage` otherwise.
fn sse_error(kind: Kind, code: &str, args: &[&str], en: &str, finish: Option<&str>, usage: Option<(usize, usize)>) -> Bytes {
    let mut chunk = chunk_json(kind, &format!("[{en}]"), finish, usage);
    chunk["buriti_error"] = serde_json::from_str(&crate::errcode::coded(code, args, en)).unwrap_or(serde_json::Value::Null);
    Bytes::from(format!("data: {chunk}\n\n"))
}

/// What the kernels and the attention really use in this process, plus the BURITI_* diagnostic switches that are set (report lines).
pub(crate) fn kernel_state_lines() -> Vec<String> {
    let mut v = kernels::state_lines();
    v.push(vmath::attention_state());
    v.push(model::blas::state_line());
    v.extend(threadtune::report_line()); // a75: the thread choice on two kinds of cores, when one was made
    // the diagnostic switches that are set (names and short values only; never a path, a key or a folder)
    let mut set: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("BURITI_") && !["KEY", "HOME", "ENGINE", "DIR", "PATH", "TOKEN", "FILE", "PORT", "TEST", "PLANT", "HF_BASE"].iter().any(|w| k.contains(w)))
        .map(|(k, val)| format!("{k}={}", val.chars().take(24).collect::<String>()))
        .collect();
    set.sort();
    v.push(if set.is_empty() { "Diagnostic switches set in the environment: none".to_string() } else { format!("Diagnostic switches set in the environment: {}", set.join(" ")) });
    v
}

/// Diagnostic only (`BURITI_FORCE_GENERIC=1`, read once per process, environment only: the web interface cannot set it): no SIMD kernels
/// are used (no AVX2/F16C on x86-64, no NEON on ARM64), so every operation takes the generic (scalar) path, the one a CPU without those
/// instructions runs. The kernels give identical results by design, so the output must equal the fast path
/// (D166). Slower: for tests and CI only.
pub(crate) fn force_generic() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("BURITI_FORCE_GENERIC").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Tokens do prompt processados por passada no prefill (padrão 32; `BURITI_PREFILL_BATCH` só para experimentos de
/// desempenho: o resultado numérico não muda com o tamanho do lote, os kernels de 1, 4 e 8 ativações são idênticos).
fn prefill_batch() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PREFILL_BATCH").ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| (1..=1024).contains(&n)).unwrap_or_else(model::blas::default_batch))
}

/// The tokens per pass of the prompts of THIS model: what the trial at its load chose on a Mac (`model::macauto`, a72; only when no switch
/// fixed the pass or the library), else `prefill_batch()`.
fn prefill_batch_of(model: &Model) -> usize {
    model::macauto::pass_of(model).unwrap_or_else(prefill_batch)
}

/// Amostragem, na ordem padrão do llama.cpp: penalidades (repetição, frequência, presença) → top-k → top-p →
/// min-p → temperatura → sorteio. A temperatura vem por ÚLTIMO: ela redistribui as probabilidades só entre os
/// candidatos que já passaram nos cortes (aplicar antes alargaria ou estreitaria o top-p).
#[derive(Clone, Copy, Debug)]
struct Sampling {
    temperature: f32,
    /// 0 = sem corte por top-k
    top_k: usize,
    /// 1.0 = sem corte por top-p
    top_p: f32,
    /// 0.0 = sem corte por min-p
    min_p: f32,
    repeat_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    seed: Option<u64>,
    /// not used by the sampler: report log-probabilities with this many alternatives (D91)
    logprobs: Option<usize>,
}

impl Sampling {
    /// Padrões do motor com os parâmetros que o pedido trouxe por cima.
    fn with(mut self, o: &SamplingOpts) -> Self {
        self.top_p = o.top_p.unwrap_or(self.top_p);
        self.top_k = o.top_k.map(|k| k as usize).unwrap_or(self.top_k);
        self.min_p = o.min_p.unwrap_or(self.min_p);
        self.repeat_penalty = o.repeat_penalty.unwrap_or(self.repeat_penalty);
        self.frequency_penalty = o.frequency_penalty.unwrap_or(self.frequency_penalty);
        self.presence_penalty = o.presence_penalty.unwrap_or(self.presence_penalty);
        self.seed = o.seed.or(self.seed);
        self.logprobs = o.logprobs;
        self
    }
}

/// Maior grade de fatias por lado aceita (3×3 + visão geral = 10 blocos de 64 vetores; o contexto decide o resto).
const VISION_MAX_GRID: usize = 3;

/// What the page must prepare for this encoder: square tiles (SmolVLM) or one resized image (Qwen3-VL).
fn vision_caps(t: &vision::Tower) -> crate::image::VisionCaps {
    match t {
        vision::Tower::Smol(m) => vision::prompt::caps(m, VISION_MAX_GRID),
        vision::Tower::Qwen(_, rule) | vision::Tower::Glm(_, rule) | vision::Tower::G4(_, rule) => crate::image::VisionCaps { tile: rule.factor, per_tile: 1, max_grid: 0, longest_edge: 0, fit: Some(*rule) },
    }
}

/// The image or audio companion of a model: `<model name without .gguf>.mmproj.gguf` beside it.
fn projector_of(model_path: &std::path::Path) -> std::path::PathBuf {
    let stem = model_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    model_path.with_file_name(format!("{stem}.mmproj.gguf"))
}

/// "auto" with a companion means the CPU; an explicit "cpu" or "gpu" is respected.
fn effective_processor(setting: &str, has_projector: bool) -> String {
    if setting == "auto" && has_projector { "cpu".into() } else { setting.into() }
}

#[cfg(test)]
#[test]
fn auto_keeps_models_with_a_companion_on_the_cpu() {
    assert_eq!(effective_processor("auto", true), "cpu");
    assert_eq!(effective_processor("auto", false), "auto");
    assert_eq!(effective_processor("gpu", true), "gpu");
    assert_eq!(effective_processor("cpu", false), "cpu");
    assert_eq!(projector_of(std::path::Path::new("a/m.q8.gguf")), std::path::Path::new("a/m.q8.mmproj.gguf"));
}

/// Procura `<nome do modelo sem .gguf>.mmproj.gguf` ao lado do modelo (é como o catálogo grava o par). Falha de leitura ou
/// projeção que não combina com o modelo: segue só com texto (aviso no console), nunca derruba o carregamento.
fn load_vision(model_path: &std::path::Path, model: &Model, ctx: usize, threads: usize) -> Option<vision::Tower> {
    model.tok.image_slot_id()?;
    let stem = model_path.file_stem()?.to_string_lossy().into_owned();
    let p = model_path.with_file_name(format!("{stem}.mmproj.gguf"));
    if !p.is_file() {
        return None;
    }
    let max = std::env::var("BURITI_VISION_MAX_TOKENS").ok().and_then(|v| v.parse::<usize>().ok());
    let opened = gguf::Gguf::open(&p).and_then(|g| {
        // the projector must produce what this language model takes: same width and, for Qwen3-VL, the same DeepStack parts
        let mismatch = || "the projection does not match the model".to_string();
        if vision::gemma4v::is_gemma4v(&g) {
            // Gemma 4 (E2B, E4B): the same mmproj file also carries the audio tower, which this loader does not read
            let m = vision::gemma4v::G4Mmproj::from_gguf(g)?;
            if !model.is_gemma4() || m.out_dim() != model.image_input_dim() {
                return Err(mismatch());
            }
            let rule = m.fit_rule(ctx, threads, max);
            Ok(vision::Tower::G4(m, rule))
        } else if vision::glm4v::is_glm4v(&g) {
            let m = vision::glm4v::GlmMmproj::from_gguf(g)?;
            if !model.is_mrope() || m.out_dim() != model.image_input_dim() {
                return Err(mismatch());
            }
            let rule = m.fit_rule(ctx, threads, max);
            Ok(vision::Tower::Glm(m, rule))
        } else if vision::qwen3vl::is_qwen3vl(&g) {
            let m = vision::qwen3vl::QwenMmproj::from_gguf(g)?;
            if !model.is_mrope() || m.hp.proj_dim != model.cfg.n_embd || m.out_dim() != model.image_input_dim() {
                return Err(mismatch());
            }
            let rule = m.fit_rule(ctx, threads, max);
            Ok(vision::Tower::Qwen(m, rule))
        } else {
            let m = vision::mmproj::Mmproj::from_gguf(g)?;
            if model.is_mrope() || m.hp.proj_dim != model.cfg.n_embd {
                return Err(mismatch());
            }
            Ok(vision::Tower::Smol(m))
        }
    });
    match opened {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("[native] mmproj ignored ({}): {e}", p.display());
            None
        }
    }
}

/// The audio encoder in `<model name without .gguf>.mmproj.gguf`, when the text model has an audio format (Voxtral). Any
/// problem leaves the model as text only, with a note on the console.
/// How much of the audio reaches the model (D114). "auto" asks for the detailed mode only where the double cost fits: a
/// context of 8192 or more on a machine with about 16 GB of RAM.
fn audio_pooling(setting: &str, ctx: usize, ram_total_mb: u64) -> audio::Pooling {
    match setting {
        "high" => audio::Pooling::HuggingFace,
        "auto" if ctx >= 8192 && ram_total_mb >= 12_000 => audio::Pooling::HuggingFace,
        _ => audio::Pooling::LlamaCpp,
    }
}

#[cfg(test)]
#[test]
fn audio_detail_follows_the_choice_and_the_machine() {
    use audio::Pooling::{HuggingFace as High, LlamaCpp as Normal};
    for (setting, ctx, ram, want) in [("normal", 32768, 64_000, Normal), ("high", 512, 4_000, High), ("auto", 8192, 16_000, High), ("auto", 8191, 64_000, Normal), ("auto", 32768, 8_000, Normal)] {
        assert!(audio_pooling(setting, ctx, ram) == want, "{setting} {ctx} {ram}");
    }
}

fn load_audio(model_path: &std::path::Path, model: &Model) -> Option<(audio::AudioMmproj, Vec<String>)> {
    model.tok.audio_marks()?;
    let stem = model_path.file_stem()?.to_string_lossy().into_owned();
    let p = model_path.with_file_name(format!("{stem}.mmproj.gguf"));
    if !p.is_file() {
        return None;
    }
    match audio::AudioMmproj::open(&p) {
        Ok(m) if m.hp.proj_dim == model.cfg.n_embd => {
            let languages = gguf::Gguf::open(&p)
                .ok()
                .and_then(|g| g.meta.get("general.languages").and_then(|v| v.as_arr()).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()))
                .unwrap_or_default();
            Some((m, languages))
        }
        Ok(_) => {
            eprintln!("[native] audio mmproj ignored: its projection does not match the model ({})", p.display());
            None
        }
        Err(e) => {
            eprintln!("[native] audio mmproj ignored ({}): {e}", p.display());
            None
        }
    }
}

/// Chat with attached audio (D99/D100). As with images, no older message is dropped: the audio points to a message.
fn generate_audio(model: &Model, am: Option<(&audio::AudioMmproj, audio::Pooling)>, gpu: Option<&Gpu>, sess: &mut Session, req: &ChatRequest, asr: Option<&Option<String>>, tx: &mpsc::Sender<Bytes>, constraint: Option<crate::grammar::Constraint>) {
    let ctx = sess.ctx();
    let max_new = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0), top_k: 20, top_p: 0.8, min_p: 0.0, repeat_penalty: 1.05, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
        .with(&req.sampling);
    let fail = |code: &str, params: &[&str], text: &str| {
        let _ = tx.blocking_send(sse_error(Kind::Chat, code, params, text, Some("stop"), Some((0, 0))));
    };
    let Some((am, pooling)) = am else {
        return fail("err_audio_unsupported", &[], "The active model or engine does not accept audio.");
    };
    let clips: Vec<audio::AudioClip> = req.audios.iter().map(|a| audio::AudioClip { msg: a.msg, samples: a.samples.as_slice().into() }).collect();
    let built = match (asr, clips.first()) {
        (Some(language), Some(c)) => audio::build_transcription_prompt(&model.tok, am, c.samples.clone(), language.as_deref(), pooling),
        _ => audio::build_chat_prompt(&model.tok, am, &req.messages, &clips, pooling),
    };
    match built {
        Ok((prompt, ap)) if prompt.len() + max_new < ctx => {
            run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, Some(Media::Audio(&ap, am)), gpu, constraint);
        }
        Ok((prompt, _)) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_ctx_short", &[], "The message is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        }
        Err(e) => fail("err_audio_invalid", &[], &format!("invalid audio: {e}")),
    }
}

/// Vectors that replace token embeddings at some prompt positions: an image or an audio.
enum Media<'a> {
    Image(&'a vision::prompt::ImagePrompt, &'a vision::mmproj::Mmproj),
    Audio(&'a audio::AudioPrompt, &'a audio::AudioMmproj),
    /// Gemma 4 audio (A20-G4AUD)
    G4Audio(&'a audio::g4::G4AudioPrompt, &'a audio::g4::G4Mmproj),
    /// Qwen3-VL (D105): also carries the 3D positions of the image
    Qwen(&'a vision::qwen3vl::QwenPrompt, &'a vision::qwen3vl::QwenMmproj),
    /// GLM-OCR: the same prompt structure (one block of image vectors with a token grid), another tower
    Glm(&'a vision::qwen3vl::QwenPrompt, &'a vision::glm4v::GlmMmproj),
    /// Gemma 4: the same prompt structure (a block of image vectors per image), the Gemma 4 tower; no 3D positions
    G4(&'a vision::qwen3vl::QwenPrompt, &'a vision::gemma4v::G4Mmproj),
    /// Gemma 4 with pictures and sound in the same prompt (a69)
    G4Mix(&'a gemma4_mix::MixPrompt, &'a dyn gemma4_mix::MixEncoders),
}

impl Media<'_> {
    /// identifies the content, so the KV cache of its positions is reused only for the same one
    fn key(&self) -> u64 {
        match self {
            Media::Image(p, _) => p.key,
            Media::Audio(p, _) => p.key,
            Media::G4Audio(p, _) => p.key,
            Media::Qwen(p, _) | Media::Glm(p, _) | Media::G4(p, _) => p.key,
            Media::G4Mix(p, _) => p.key,
        }
    }
    fn slots(&self) -> &[usize] {
        match self {
            Media::Image(p, _) => &p.slots,
            Media::Audio(p, _) => &p.slots,
            Media::G4Audio(p, _) => &p.slots,
            Media::Qwen(p, _) | Media::Glm(p, _) | Media::G4(p, _) => &p.slots,
            Media::G4Mix(p, _) => &p.slots,
        }
    }
    fn dim(&self) -> usize {
        match self {
            Media::Image(_, m) => m.hp.proj_dim,
            Media::Audio(_, m) => m.hp.proj_dim,
            Media::G4Audio(_, m) => m.hp.proj_dim,
            Media::Qwen(_, m) => m.out_dim(),
            Media::Glm(_, m) => m.out_dim(),
            Media::G4(_, m) => m.out_dim(),
            Media::G4Mix(_, e) => e.dim(),
        }
    }
    fn embeddings(&self, cancel: &(dyn Fn() -> bool + Sync)) -> Result<Vec<f32>, String> {
        match self {
            Media::Image(p, m) => p.embeddings(m),
            Media::Audio(p, m) => p.embeddings(m, Some(cancel)),
            Media::G4Audio(p, m) => p.embeddings(m, Some(cancel)),
            Media::Qwen(p, m) => p.embeddings(m, Some(cancel)),
            Media::G4Mix(p, e) => p.embeddings(*e, cancel),
            Media::Glm(p, m) => {
                let mut out = Vec::with_capacity(p.slots.len() * m.out_dim());
                for im in &p.images {
                    let (w, h) = im.size.ok_or("the image has no size")?;
                    out.extend(vision::glm4v::encode(m, &im.tiles[0], w, h, Some(cancel))?);
                }
                if out.len() != p.slots.len() * m.out_dim() {
                    return Err("the tower returned an unexpected number of vectors".into());
                }
                Ok(out)
            }
            Media::G4(p, m) => {
                let mut out = Vec::with_capacity(p.slots.len() * m.out_dim());
                for im in &p.images {
                    let (w, h) = im.size.ok_or("the image has no size")?;
                    out.extend(vision::gemma4v::encode(m, &im.tiles[0], w, h, Some(cancel))?);
                }
                if out.len() != p.slots.len() * m.out_dim() {
                    return Err("the tower returned an unexpected number of vectors".into());
                }
                Ok(out)
            }
        }
    }
    fn spans(&self) -> &[model::ImageSpan] {
        match self {
            Media::Qwen(p, _) | Media::Glm(p, _) => &p.spans,
            _ => &[],
        }
    }
}

fn generate(model: &Model, mm: Option<&vision::Tower>, gpu: Option<&Gpu>, sess: &mut Session, req: &ChatRequest, tx: &mpsc::Sender<Bytes>, constraint: Option<crate::grammar::Constraint>) {
    let ctx = sess.ctx();
    let max_new = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0), top_k: 20, top_p: 0.8, min_p: 0.0, repeat_penalty: 1.05, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
        .with(&req.sampling);

    // com imagem: sem descartar mensagens antigas (o índice da imagem e o cache dependem delas)
    if !req.images.is_empty() {
        let Some(mm) = mm else {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_novision", &[], "The active model does not accept images.", Some("stop"), Some((0, 0))));
            return;
        };
        let mm = match mm {
            vision::Tower::Smol(m) => m,
            vision::Tower::Qwen(m, _) => return generate_qwen_image(model, MrTower::Qwen(m), gpu, sess, req, tx, constraint, sampling),
            vision::Tower::Glm(m, _) => return generate_qwen_image(model, MrTower::Glm(m), gpu, sess, req, tx, constraint, sampling),
            vision::Tower::G4(m, _) => return generate_qwen_image(model, MrTower::G4(m), gpu, sess, req, tx, constraint, sampling),
        };
        match vision::prompt::build_prompt(&model.tok, mm.hp.n_tokens(), &req.messages, &req.images) {
            Ok((prompt, ip)) if prompt.len() + max_new < ctx => {
                run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, Some(Media::Image(&ip, mm)), gpu, constraint);
            }
            Ok((prompt, _)) => {
                let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_ctx_over", &[], "The message with the image is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
            }
            Err(e) => {
                let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_process", &[&e], &format!("Failed to process the image: {e}"), Some("stop"), Some((0, 0))));
            }
        }
        return;
    }
    // prompt: se não couber no contexto, descarta as mensagens mais antigas (mantém a última)
    let mut msgs: Vec<ChatMsg> = req.messages.clone();
    // DeepSeek-V4.1: a grammar would be applied inside the open reasoning block, so a constrained answer is asked without thinking
    let thinking = req.sampling.enable_thinking.unwrap_or_else(|| model.tok.thinking_default()) && !(constraint.is_some() && model.is_ds41()); // D173; a77: the default is per model (off for Gemma 4)
    let truncate = req.sampling.truncate_history_thinking.unwrap_or(false); // A19: only the Granite 4 format reads it
    let effort = req.sampling.reasoning_effort.as_deref(); // A21: the gpt-oss (Harmony) format reads it; a77: K2-Horizon too
    let mut prompt = model.tok.chat_prompt_full(&msgs, None, thinking, truncate, effort);
    while prompt.len() + max_new > ctx && msgs.len() > 1 {
        let drop_at = if msgs[0].role == "system" && msgs.len() > 2 { 1 } else { 0 };
        msgs.remove(drop_at);
        prompt = model.tok.chat_prompt_full(&msgs, None, thinking, truncate, effort);
    }
    // Muse Glimmer: a grammar applies to the answer, not to the message header the model would write first
    if constraint.is_some() {
        model.tok.muse_force_final(&mut prompt);
    }
    if prompt.len() + 1 >= ctx {
        let _ = tx.blocking_send(sse_error(Kind::Chat, "err_ctx_short", &[], "The message is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        return;
    }
    run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, None, gpu, constraint);
}

/// The towers that feed one image of any size with a token grid to an M-RoPE language model: Qwen3-VL and GLM-OCR.
#[derive(Clone, Copy)]
enum MrTower<'t> {
    Qwen(&'t vision::qwen3vl::QwenMmproj),
    Glm(&'t vision::glm4v::GlmMmproj),
    G4(&'t vision::gemma4v::G4Mmproj),
}

impl<'t> MrTower<'t> {
    fn factor(&self) -> usize {
        match self {
            MrTower::Qwen(m) => m.factor(),
            MrTower::Glm(m) => m.factor(),
            MrTower::G4(m) => m.factor(),
        }
    }
    fn media<'a>(&self, qp: &'a vision::qwen3vl::QwenPrompt) -> Media<'a>
    where
        't: 'a,
    {
        match *self {
            MrTower::Qwen(m) => Media::Qwen(qp, m),
            MrTower::Glm(m) => Media::Glm(qp, m),
            MrTower::G4(m) => Media::G4(qp, m),
        }
    }
}

/// Chat with an image on Qwen3-VL (D105). An image is large next to a small context (up to half of it), so instead of
/// reserving the whole answer length up front, the answer gets what is left, as long as that is at least 256 tokens.
#[allow(clippy::too_many_arguments)]
fn generate_qwen_image(model: &Model, tower: MrTower, gpu: Option<&Gpu>, sess: &mut Session, req: &ChatRequest, tx: &mpsc::Sender<Bytes>, constraint: Option<crate::grammar::Constraint>, sampling: Sampling) {
    let ctx = sess.ctx();
    let want = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    match vision::qwen3vl::build_prompt(&model.tok, tower.factor(), &req.messages, &req.images) {
        Ok((prompt, qp)) if prompt.len() + want.min(256) < ctx => {
            let max_new = want.min(ctx - prompt.len() - 1);
            run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, Some(tower.media(&qp)), gpu, constraint);
        }
        Ok((prompt, _)) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_ctx_over", &[], "The message with the image is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        }
        Err(e) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_img_process", &[&e], &format!("Failed to process the image: {e}"), Some("stop"), Some((0, 0))));
        }
    }
}

/// O que encerra a geração além do fim de texto do modelo: textos do pedido, ids de tokens extras (fim de
/// arquivo/lacuna dos modelos de código) e o sufixo do FIM (o modelo voltou a copiar o que já existe).
struct Stops<'a> {
    texts: &'a [String],
    ids: &'a [u32],
    suffix: Option<&'a str>,
}

/// Completa texto cru (`/v1/completions`), com preenchimento no meio se houver `suffix`. Amostragem
/// própria para código: temperatura baixa e SEM penalidade de repetição (identificadores se repetem).
fn complete(model: &Model, gpu: Option<&Gpu>, sess: &mut Session, req: &CompletionRequest, tx: &mpsc::Sender<Bytes>) {
    let ctx = sess.ctx();
    let max_new = (req.max_tokens.unwrap_or(256) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.2).clamp(0.0, 2.0), top_k: 40, top_p: 0.95, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
        .with(&req.sampling);
    // orçamento: o do pedido (ou o padrão do FIM, já resolvido em `openai.rs`), nunca acima do que cabe no contexto
    let ctx_budget = ctx.saturating_sub(max_new);
    let budget = req.max_prompt_tokens.map_or(ctx_budget, |n| n.min(ctx_budget));
    match completion_prompt(&model.tok, &req.prompt, req.suffix.as_deref(), budget) {
        Ok(prompt) => {
            let ids = model.tok.code_stop_ids();
            run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &ids, suffix: req.suffix.as_deref() }, Kind::Text, tx, None, gpu, None)
        }
        Err(()) => {
            let _ = tx.blocking_send(sse_usage(Kind::Text, "", Some("length"), Some((0, 0))));
        }
    }
}

/// Monta o prompt de completar texto; se passar do orçamento de tokens, corta o INÍCIO do texto antes do
/// cursor e o FIM do texto depois do cursor (o que está perto do cursor é o que mais importa), em linhas inteiras e
/// com cortes estáveis entre teclas (política e testes em `engine::trim_fim_prompt`, compartilhada com o llama.cpp).
fn completion_prompt(tok: &tokenizer::Tokenizer, prefix: &str, suffix: Option<&str>, budget: usize) -> Result<Vec<u32>, ()> {
    let build = |pre: &str, suf: &str| match suffix {
        Some(_) => tok.fim_prompt(pre, suf),
        None => Some(tok.raw_prompt(pre)),
    };
    let (pre, suf) = engine::trim_fim_prompt(prefix, suffix.unwrap_or(""), budget, |p, s| build(p, s).map(|ids| ids.len())).ok_or(())?;
    build(pre, suf).ok_or(())
}

/// Quantos tokens do início de `prompt` já têm o KV calculado na sessão (D76); a sessão fica truncada nesse ponto, e o prefill
/// recomeça nele. Vale para a CPU e para a GPU (o KV da GPU é posicional: reaproveitar = começar na posição `n`).
/// - O cache só vale para quem o escreveu: se o processador mudou (CPU/GPU), ele é descartado. (Modelo e contexto não precisam de
///   conferência: a sessão nasce com o modelo carregado e com o contexto dele, e uma nova carga cria uma sessão nova.)
/// - Com imagem (`image_limit` = chave da imagem e primeira posição de imagem) os ids dos vetores são todos iguais: o KV das
///   posições de imagem só vale se for a MESMA imagem.
/// - Ao menos o último token é recalculado, para obter os logits.
fn reusable_prefix(sess: &mut Session, prompt: &[u32], gpu: bool, image_limit: Option<(u64, usize)>) -> usize {
    let owner = if gpu { 2 } else { 1 };
    if sess.cache_owner != owner || sess.tokens.len() > sess.ctx() {
        sess.tokens.clear();
        sess.img_key = 0;
        sess.cache_owner = owner;
    }
    let mut common = sess.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if let Some((key, first_slot)) = image_limit {
        if sess.img_key != key {
            common = common.min(first_slot);
        }
    }
    #[cfg(test)]
    {
        common += PLANT_EXTRA_REUSE.with(|c| c.get()); // bug plantado pelos testes: reaproveita tokens demais
        // A44 plants (`BURITI_PLANT_A44_REUSE`): 10 = the reuse stops early, 11 = the cache survives a different first token,
        // 12 = the whole old prompt (and its checkpoint) is used past the first difference
        if crate::openai::reuse_plant(10) {
            common = common.saturating_sub(40);
        }
        if crate::openai::reuse_plant(11) && common == 0 {
            common = sess.tokens.len();
        }
        if crate::openai::reuse_plant(12) {
            common = sess.tokens.len();
        }
    }
    let mut common = common.min(prompt.len().saturating_sub(1)); // ao menos o último token é recalculado
    // Qwen3.5 (D167): a recurrent state cannot be cut at `common`; it keeps the live state, restores its checkpoint or starts over
    if let Some(r) = sess.rec.as_mut() {
        common = r.resume(common);
    }
    // DeepSeek-V4.1: the state is cut back exactly when its rings still hold the rows, otherwise it starts over
    if let Some(d) = sess.ds41.as_mut() {
        common = d.resume(common);
    }
    // Gemma 4 (D245 draft): the sliding layers keep only their window; a rewind below what they still hold starts over
    let resumed = common;
    let common = sess.g4_clamp_rewind(common);
    // LFM2/LFM3 with the sliding buffer (A24): when the buffer cannot be rewound the answer is 0 and the recurrent state, already restored to a snapshot, starts over too
    // only when a restored snapshot (resumed > 0) was thrown away: a plain 0 from `resume` already zeroed the state itself
    if common == 0 && resumed > 0 && !model::qwen35::plant_keep_state() {
        if let Some(r) = sess.rec.as_mut() {
            r.restart();
        }
    }
    sess.tokens.truncate(common);
    common
}

#[cfg(test)]
thread_local! {
    /// Só para o teste com dentes (D78): manda o pedido FIM para a sessão do chat.
    static PLANT_FIM_TO_CHAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Only for the test with teeth of D127: `run` does not compare the adapter set of the cache with the model's.
    static PLANT_SKIP_LORA_KEY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Só para o teste com dentes: soma tokens ao prefixo reaproveitado (por thread, não contamina os outros testes).
    static PLANT_EXTRA_REUSE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[allow(clippy::too_many_arguments)]
fn run(model: &Model, sess: &mut Session, prompt: Vec<u32>, max_new: usize, sampling: Sampling, stops: &Stops, kind: Kind, tx: &mpsc::Sender<Bytes>, media: Option<Media>, gpu: Option<&Gpu>, mut constraint: Option<crate::grammar::Constraint>) {
    let _ = &gpu; // sem a feature `gpu` o parâmetro não é usado
    let ctx = sess.ctx();
    if prompt.is_empty() {
        let _ = tx.blocking_send(sse_usage(kind, "", Some("stop"), Some((0, 0))));
        return;
    }
    // o cliente já saiu enquanto o pedido esperava a vez (o editor cancela a cada tecla): não gasta o prefill
    if tx.is_closed() {
        return;
    }

    // reaproveita o KV cache do prefixo comum com o pedido anterior (D76): só os tokens depois dele são processados
    let image_limit = media.as_ref().map(|m| (m.key(), m.slots().first().copied().unwrap_or(0)));
    // the adapters of this request (a70): every cache below is compared with this key
    let lora_key = model.lora_key_of(sess);
    // the conversation left behind (P25, memory only): keep it before this prompt overwrites it, take it back if it fits better.
    // Before the check of the adapters, so that a request with another set does not throw it away
    if gpu.is_none() && media.is_none() {
        let n = chat_stash::switch(sess, &prompt, lora_key);
        if n > 0 {
            eprintln!("[native] previous conversation: {n} tokens taken back from memory");
        }
    }
    // D127: a cache computed under another set of adapters (or none) is wrong for this one: start from nothing
    #[cfg(test)]
    let plant_skip = PLANT_SKIP_LORA_KEY.with(|c| c.get()); // bug planted by the tests: reuse the cache of another adapter set
    #[cfg(not(test))]
    let plant_skip = false;
    if sess.lora_key != lora_key && !plant_skip {
        sess.tokens.clear();
        sess.img_key = 0;
        sess.lora_key = lora_key;
    }
    // saved conversation state (A28): text on the CPU only; it fills the cache before the reuse below looks at it
    let conv = crate::convstate::current().filter(|_| gpu.is_none() && media.is_none());
    if let Some(c) = &conv {
        let t = Instant::now();
        let key = if lora::plant70(6) { model.lora_key() } else { lora_key };
        let arch = model::expert_card::state_arch(model.prefix_arch(), sess);
        let n = crate::convstate::restore(c, sess, &prompt, key, &arch);
        if n > 0 {
            eprintln!("[native] saved conversation state: {n} tokens restored in {:.1}s", t.elapsed().as_secs_f32());
        }
    }
    // ROADMAP 115: the start that this prompt has in common with a request of another slot is taken from it, not computed again
    let share_key = if lora::plant70(5) { model.lora_key() } else { lora_key };
    let share = if gpu.is_none() && media.is_none() { prefix_share::Turn::begin(sess, &prompt, share_key, &|| tx.is_closed()) } else { None };
    let common = reusable_prefix(sess, &prompt, gpu.is_some(), image_limit);
    // A68: a Qwen3.5 file with its own multi-token-prediction block (CPU, text only)
    let q35_head = spec::enabled() && gpu.is_none() && media.is_none() && model.spec_supported() && model.q35_head_on();
    let head_from = model::Model::q35_head_from(prompt.len());
    if q35_head {
        model.q35_head_begin(sess, &prompt, common);
    }
    // 3D positions of this sequence (Qwen3-VL); the reused prefix has the same ones, as it needs the same images
    sess.spans = media.as_ref().map_or_else(Vec::new, |m| m.spans().to_vec());
    // vetores de imagem ou áudio só são calculados (a torre custa segundos por bloco) se alguma posição deles for recalculada
    let mut embd: Vec<f32> = Vec::new();
    if let Some(m) = &media {
        if m.slots().last().is_some_and(|&p| p >= common) {
            sess.img_key = 0; // o KV das posições de imagem vai ser reescrito
            let t_tower = Instant::now();
            let tower = m.embeddings(&|| tx.is_closed());
            if std::env::var_os("BURITI_DIAG").is_some() {
                // the tower runs BEFORE the prefill clock starts, so the "prompt: N tokens in Xs" line never includes it
                eprintln!("[native] diag media tower: {} vector(s) in {:.2}s ({})", m.slots().len(), t_tower.elapsed().as_secs_f32(), if tower.is_ok() { "ok" } else { "error" });
            }
            match tower {
                Ok(e) => embd = e,
                Err(e) => {
                    if tx.is_closed() {
                        return;
                    }
                    let (code, what, e) = match m {
                        Media::G4Mix(..) => gemma4_mix::blame(&e),
                        Media::Image(..) | Media::Qwen(..) | Media::Glm(..) | Media::G4(..) => ("err_img_process", "image", e.as_str()),
                        Media::Audio(..) | Media::G4Audio(..) => ("err_audio_invalid", "audio", e.as_str()),
                    };
                    let _ = tx.blocking_send(sse_error(kind, code, &[e], &format!("Failed to process the {what}: {e}"), Some("stop"), Some((0, 0))));
                    return;
                }
            }
        }
    }

    let t0 = Instant::now();
    // prefill em lotes: cada linha de pesos é lida uma vez por lote, não uma vez por token
    let mut i = common;
    // Qwen3.5 (D167): the recurrent state is checkpointed right before the last prompt token, so a repeated or extended prompt
    // can restart from there (the KV cache of the other models is simply cut)
    let rec_cut = if sess.rec.is_some() { prompt.len() - 1 } else { usize::MAX };
    if i == rec_cut {
        if let Some(r) = sess.rec.as_mut() {
            r.checkpoint();
        }
    }
    while i < prompt.len() {
        if tx.is_closed() {
            return; // cliente saiu no meio do prefill (pode levar dezenas de segundos a CPU): o cache fica consistente até aqui
        }
        // GPU (D69): o lote vai para a placa (as GEMMs processam o lote inteiro de uma vez); só o último lote calcula os logits
        #[cfg(feature = "gpu")]
        if let Some(g) = gpu {
            // whole model: one batch; divided with the CPU (a68): the rest of the prompt, unless the client leaves
            match gpu_run::prefill(model, g, sess, &prompt, i, true, &|| tx.is_closed()) {
                Ok(end) => i = end,
                Err(e) => {
                    sess.tokens.clear(); // o KV da GPU pode estar pela metade: nada dele é reaproveitado
                    let _ = tx.blocking_send(sse_error(kind, "err_gpu_fail", &[&e], &format!("GPU failure: {e}"), Some("stop"), Some((0, 0))));
                    return;
                }
            }
            continue;
        }
        let mut end = (i + prefill_batch_of(model)).min(prompt.len());
        if i < rec_cut && end > rec_cut {
            end = rec_cut;
        }
        if let Some(r) = sess.rec.as_ref() {
            end = r.cap_batch(i, end); // D198: stop at the next multiple of the ring stride
        }
        let ev: Vec<(usize, &[f32])> = match &media {
            Some(m) if !embd.is_empty() => {
                let d = m.dim();
                m.slots().iter().enumerate().filter(|(_, &p)| p >= i && p < end).map(|(k, &p)| (p - i, &embd[k * d..(k + 1) * d])).collect()
            }
            _ => Vec::new(),
        };
        // A68: the multi-token-prediction block reads the hidden rows of the end of the prompt
        let tap = q35_head && end > head_from;
        if tap {
            sess.all_hidden = Some(Vec::with_capacity((end - i) * model.cfg.n_embd));
        }
        model.forward_batch_embd(sess, &prompt[i..end], &ev, i, end == prompt.len());
        if let Some(rows) = if tap { sess.all_hidden.take() } else { None } {
            let skip = head_from.saturating_sub(i);
            model.q35_head_note(sess, i + skip, &rows[skip * model.cfg.n_embd..]);
        }
        sess.tokens.extend_from_slice(&prompt[i..end]);
        i = end;
        if let Some(t) = &share {
            t.progress(sess);
        }
        if let Some(r) = sess.rec.as_mut() {
            r.mark(rec_cut); // D198: ring snapshot on a multiple of the stride
            if i == rec_cut {
                r.checkpoint();
            }
        }
    }
    if let Some(m) = &media {
        sess.img_key = m.key();
    }
    let prefill = t0.elapsed().as_secs_f32();
    if std::env::var_os("BURITI_DIAG").is_some() {
        let mv: f64 = model::MV_NS.iter().map(|p| p.load(Ordering::Relaxed) as f64 / 1e9).sum();
        let ph: Vec<f64> = model::PH_NS.iter().map(|p| p.swap(0, Ordering::Relaxed) as f64 / 1e9).collect();
        eprintln!("[native] diag prefill {prefill:.2}s: multiplications {mv:.2}s (inside: quantize activation {:.2}s, transpose {:.2}s) | attention {:.2}s | silu {:.2}s | rest {:.2}s", ph[4], ph[5], ph[1], ph[2], prefill as f64 - mv - ph[1] - ph[2]);
    }
    if std::env::var_os("BURITI_DIAG").is_some() {
        let z = model::nc::zero_counts();
        if z[0] > 0 {
            eprintln!("[native] diag expert activations: {:.1}% zero ({:.1}% in all-zero groups of 8, {:.1}% in groups of 32)", 100.0 * z[1] as f64 / z[0] as f64, 100.0 * z[2] as f64 / z[0] as f64, 100.0 * z[3] as f64 / z[0] as f64);
        }
    }
    let n_prefill = prompt.len() - common;

    let mut rng = match sampling.seed {
        Some(s) => Rng::from_seed(s),
        None => Rng::new(),
    };
    let mut utf8 = Utf8Stream::default();
    let mut started = false; // já saiu o primeiro texto da resposta?
    let t1 = Instant::now();
    let mut generated = 0usize;
    let mut finish = "length";
    // textos de parada: segura o final do texto que ainda pode virar o começo de um deles
    let mut stopper = stopper::Stopper::new(stops.texts, stops.suffix);
    // `logprobs` (D91): nothing is copied or computed unless the request asked for them
    // gpt-oss (D171): the output is Harmony text; the splitter sends the analysis as `reasoning_content` and the final message as
    // `content`, so the channel header words never reach the page. Chat only. `logprobs` are not supported for this family: the text
    // they describe is split in two streams (documented in D171), so the tracker stays off.
    let hids = if kind == Kind::Chat { model.tok.harmony_ids() } else { None };
    let mut harmony = hids.map(gptoss::harmony::Splitter::new);
    // gpt-oss tool calls (`tools/harmony.rs`): a finished call goes out as a marker in the content text, but only when the prompt offers tools
    // (the system block says so, within its first tokens); without tools a call is dropped, as before
    let harmony_calls = hids.is_some() && {
        let head: Vec<u8> = prompt[..prompt.len().min(256)].iter().flat_map(|&id| model.tok.token_bytes(id)).collect();
        String::from_utf8_lossy(&head).contains(gptoss::harmony::CALLS_LINE)
    };
    let mut call_tail = String::new(); // the call that ended the generation (its closing token is a stop id: the loop never sees it as text)
    // DeepSeek-V4.1: the prompt ends inside the reasoning block; what comes before `</think>` goes out as `reasoning_content` (no logprobs, as gpt-oss)
    let mut open_think = if kind == Kind::Chat { model.tok.open_reasoning_end(&prompt) } else { None };
    // Muse Glimmer: `to=self` messages are the reasoning, the others the answer (`muse.rs`); no logprobs, as gpt-oss
    let mut muse_split = if kind == Kind::Chat { model.tok.muse_splitter(&prompt) } else { None };
    // a77: Gemma 4 opens a thought with three tokens (`<|channel>`, `thought`, newline); the mark reads as `<think>` and this filter swallows the header
    let mut g4_thought = if kind == Kind::Chat { model.tok.gemma4_thought() } else { None };
    let mut tracker = if harmony.is_some() || open_think.is_some() || muse_split.is_some() { None } else { sampling.logprobs.map(|n| crate::logprobs::Tracker::new(n, kind == Kind::Chat)) };
    // prompt-lookup speculative decoding (spec.rs): CPU, text only, plain transformer path. The output is identical to the plain loop.
    // Gemma 4 only speculates with its MTP assistant (a20): the cache ring and the hidden rows are served for that source alone
    let mtp_on = model.is_g4() && draft::current().is_some_and(|d| d.is_mtp());
    // DeepSeek-V2 family: the model's own multi-token-prediction head is a third draft source (A56 DS-5; `spec_supported()` is true for it), as the block of a Qwen3.5 file is (A68)
    let dsm_on = model.ds_mtp_on();
    let spec_on = spec::enabled() && gpu.is_none() && media.is_none() && (model.spec_supported() || mtp_on) && model::expert_card::drafts_allowed(sess);
    let mut gov = spec::Governor::default().budgeted(spec::clock_on());
    // the multi-token-prediction block of the file, when it has one
    let mut hgov = spec::Governor::for_head().budgeted(spec::clock_on());
    // the text the grammar of this request forces (ROADMAP 133), a draft like the others; Gemma 4 keeps to its assistant
    let forced = if spec_on && !mtp_on { constraint.as_ref().and_then(|c| forced_draft::Source::new(&model.tok, c)) } else { None };
    let mut fgov = spec::Governor::for_forced().budgeted(spec::clock_on());
    let batch_cap = model.spec_batch_cap(sess);
    // the draft model of this request (draft.rs), when the engine has one: its proposal is preferred, the lookup is the fallback
    let drafter = if spec_on { draft::current() } else { None };
    // the draft model is also judged by the clock (P25): it stops when it costs more than it saves; the output is the same
    let mut dgov = spec::Governor::for_draft_model().timed(spec::clock_on());
    let mut pend: Option<spec::Pending> = None;
    // continuous batching (batch.rs): the plain one-token forward below may be computed together with other requests of this model
    let mut bt = batch::Member::join(model, gpu.is_none() && media.is_none());
    // A64: a limit on the thinking, or the "answer now" button; a grammar decides every token itself, so it is not used with one
    let mut limiter = if kind == Kind::Chat && constraint.is_none() { think_limit::Limiter::here(&model.tok, &prompt, max_new) } else { None };

    let mut rests = crate::health::gentle::Rests::new();
    // a77 (`BURITI_DECODE_AWAKE=1`, diagnosis, off by default; CPU only): the other workers of this pool do not park between the jobs of
    // a token. The guard clears its flag when it is dropped, on every way out of this function (the end, a `return`, a panic).
    let awake = a77_dec::Awake::begin(gpu.is_none() && a77_dec::switches().awake);
    while generated < max_new && sess.tokens.len() < ctx {
        awake.beat();
        if tx.is_closed() {
            finish = "cancelled"; // o cliente (editor) fechou a conexão: não gasta mais CPU
            break;
        }
        rests.tick(); // the gentle mode; off, it is one atomic load
        if let Some(t) = &share {
            t.progress(sess);
        }
        let recent_from = sess.tokens.len().saturating_sub(64);
        // logprobs: the raw logits, before the grammar mask and the penalties change them in place
        if let Some(t) = tracker.as_mut() {
            t.capture(&sess.logits);
        }
        // gramática (D82): os tokens que a quebrariam ficam com logit -infinito antes da amostragem
        if let Some(c) = constraint.as_mut() {
            if !c.mask(&mut sess.logits) {
                finish = "stop";
                break;
            }
        }
        let ts = Instant::now();
        let next = match limiter.as_mut().and_then(|l| l.forced(utf8.pending() > 0)) {
            Some(t) => t,
            None => sample(&mut sess.logits, &sess.tokens[recent_from..], sampling, &mut rng),
        };
        model::PH_NS[3].fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if model.tok.eos.contains(&next) || stops.ids.contains(&next) {
            // gpt-oss: `<|call|>` is a stop id and closes a tool-call message: let the splitter release the call it holds
            if let (Some(h), Some(ids), true) = (harmony.as_mut(), hids, harmony_calls) {
                if ids.protected().contains(&next) {
                    for d in h.push(gptoss::harmony::Piece::Special(next)) {
                        if let gptoss::harmony::Delta::Call { header, body } = d {
                            call_tail.push_str(&crate::tools::harmony::call_marker(&header, &body).unwrap_or_default());
                        }
                    }
                }
            }
            finish = "stop";
            break;
        }
        generated += 1;
        if let Some(l) = limiter.as_mut() {
            l.saw(next, &model.tok.token_bytes(next));
        }
        if let Some(c) = constraint.as_mut() {
            c.accept(&model.tok.token_bytes(next));
        }
        if let Some(t) = tracker.as_mut() {
            t.token(next, utf8.pending(), |id| model.tok.token_bytes(id));
        }
        let mut text = utf8.push(&model.tok.token_bytes(next));
        if let Some(f) = g4_thought.as_mut() {
            text = f.push(next, text);
        }
        // SentencePiece com prefixo de espaço (Mistral...): o 1º token da resposta é "▁Palavra", que vira
        // " Palavra"; o espaço inicial é artefato do tokenizador e não deve aparecer no chat
        if !started && !text.is_empty() {
            started = true;
            if kind == Kind::Chat && model.tok.strips_first_space() {
                if let Some(rest) = text.strip_prefix(' ') {
                    text = rest.to_string();
                }
            }
        }
        let mut reasoning = String::new();
        if let (Some(h), Some(ids)) = (harmony.as_mut(), hids) {
            let deltas = if ids.protected().contains(&next) {
                h.push(gptoss::harmony::Piece::Special(next))
            } else if !text.is_empty() {
                h.push(gptoss::harmony::Piece::Text(&text))
            } else {
                Vec::new()
            };
            text = String::new();
            for d in deltas {
                match d {
                    gptoss::harmony::Delta::Reasoning(t) => reasoning.push_str(&t),
                    gptoss::harmony::Delta::Content(t) => text.push_str(&t),
                    gptoss::harmony::Delta::Call { header, body } => {
                        // closed by `<|end|>` or `<|return|>` instead of `<|call|>`
                        if let (true, Some(m)) = (harmony_calls, crate::tools::harmony::call_marker(&header, &body)) {
                            text.push_str(&m);
                        }
                    }
                }
            }
        }
        if let Some(s) = muse_split.as_mut() {
            if s.is_control(next) {
                s.push_special(next);
                text.clear();
            } else {
                match s.push_text(&std::mem::take(&mut text)) {
                    Some(muse::Delta::Reasoning(t)) => reasoning = t,
                    Some(muse::Delta::Content(t)) => text = t,
                    None => {}
                }
            }
        }
        if let Some(end) = open_think {
            if next == end {
                open_think = None;
                text.clear();
            } else {
                reasoning = std::mem::take(&mut text);
            }
        }
        if !reasoning.is_empty() && tx.blocking_send(sse_reasoning(&reasoning)).is_err() {
            finish = "cancelled";
            break;
        }
        if let Some(t) = tracker.as_mut() {
            t.text(&text, utf8.pending());
        }
        // com textos de parada, só sai o que já não pode ser parte de um deles
        let (out, hit) = stopper.push(&text);
        let lp = tracker.as_mut().and_then(|t| t.release(out.len()));
        if (!out.is_empty() || lp.is_some()) && tx.blocking_send(sse_logprobs(kind, &out, None, None, lp)).is_err() {
            // cliente desconectou: para de gerar (o estado do cache segue consistente)
            finish = "cancelled";
            break;
        }
        if hit {
            finish = "stop";
            break;
        }
        // the grammar is complete and nothing can follow: only an end token could be sampled, so the pass that would say so is not made (any
        // processor). Not for gpt-oss, where WHICH end token comes says what the message was. At a limit the answer ends with "length", as always
        let more = (generated < max_new && sess.tokens.len() + 1 < ctx) || crate::grammar::forced_text::plant(6);
        if more && hids.is_none() && forced_draft::enabled() && constraint.as_ref().is_some_and(|c| c.finished()) {
            if let Some(p) = pend.as_mut().filter(|p| p.matches(next)) {
                sess.tokens.push(next); // its KV was written by the draft
                p.a += 1;
            }
            finish = "stop";
            break;
        }
        let pos = sess.tokens.len();
        // speculative decoding: the sampled token is the next token of a draft that was verified in a batch (its KV is already
        // written): take it without a forward pass; the logits of the next row come from the stored hidden state
        if let Some(p) = pend.as_mut() {
            if p.matches(next) {
                sess.tokens.push(next);
                p.a += 1;
                let n_embd = model.cfg.n_embd;
                let t = Instant::now();
                model.logits_from_hidden(sess, &p.rows[p.a * n_embd..(p.a + 1) * n_embd]);
                p.secs += t.elapsed().as_secs_f64();
                continue;
            }
            // wrong guess (or the draft ran out): this token is the one the plain loop would have, forward it normally
            let g = match p.src {
                spec::Src::Model => &mut dgov,
                spec::Src::Lookup => &mut gov,
                spec::Src::Head => &mut hgov,
                spec::Src::Forced => &mut fgov,
            };
            let back = end_draft(model, sess, p, q35_head);
            g.outcome(p.draft.len(), p.a);
            g.draft_pass(p.secs + back, 1 + p.a);
            pend = None;
        }
        // look for a draft (from the draft model, else in the text so far: the prompt and what was generated), verify it in ONE batched pass
        if spec_on {
            let try_model = drafter.is_some() && dgov.want_draft();
            // while the clock still times plain passes for the draft model, nothing drafts (a few tokens at the start of a request)
            let gov_wants = !(drafter.is_some() && dgov.calibrating()) && gov.want_draft();
            let try_lookup = gov_wants && !mtp_on;
            let try_mtp = (dsm_on || q35_head) && !(drafter.is_some() && dgov.calibrating()) && hgov.want_draft();
            let try_forced = forced.is_some() && fgov.want_draft();
            let room = ctx.saturating_sub(pos + 1).min(max_new.saturating_sub(generated)).min(batch_cap - 1);
            #[cfg(test)]
            let scripted = spec::test_script_on();
            #[cfg(not(test))]
            let scripted = false;
            if room > 0 && (try_forced || try_model || try_lookup || try_mtp || scripted) {
                let mut seq: Vec<u32> = Vec::with_capacity(pos + 1);
                seq.extend_from_slice(&sess.tokens);
                seq.push(next);
                let mut src = spec::Src::Model;
                let mut draft = Vec::new();
                let t_draft = Instant::now();
                if let (true, Some(f), Some(c)) = (try_forced, forced.as_ref(), constraint.as_ref()) {
                    draft = f.draft(&model.tok, c, fgov.max_draft().min(room));
                    if !draft.is_empty() {
                        src = spec::Src::Forced;
                    }
                }
                if let (true, true, Some(d)) = (draft.is_empty(), try_model, drafter.as_ref()) {
                    draft = d.propose_with(model, sess, &seq, dgov.max_draft().min(room));
                    if draft.is_empty() {
                        dgov.draft_pass(t_draft.elapsed().as_secs_f64(), 0);
                    }
                }
                if draft.is_empty() && try_lookup {
                    src = spec::Src::Lookup;
                    draft = spec::lookup(&seq, gov.min_ngram(), gov.max_draft().min(room));
                    if let (Some(_), Some(c)) = (forced.as_ref(), constraint.as_ref()) {
                        c.keep_valid(&mut draft, |id| model.tok.token_bytes(id));
                    }
                }
                if draft.is_empty() && try_mtp {
                    src = spec::Src::Head;
                    let max = hgov.max_draft().min(room);
                    draft = if q35_head { model.q35_head_run(sess, &seq, max).map(|r| r.0).unwrap_or_default() } else { model.ds_mtp_draft(sess, &seq, max) };
                    if draft.is_empty() {
                        hgov.draft_pass(t_draft.elapsed().as_secs_f64(), 0); // it worked for nothing
                    }
                }
                #[cfg(test)]
                if let Some(d) = spec::scripted(&seq, room) {
                    (draft, src) = (d, spec::Src::Lookup);
                }
                if !draft.is_empty() {
                    let mut batch = Vec::with_capacity(draft.len() + 1);
                    batch.push(next);
                    batch.extend_from_slice(&draft);
                    let mut rows = Vec::with_capacity(batch.len() * model.cfg.n_embd);
                    bt.solo(); // the draft pass is this request's own: the others do not wait for it
                    model.forward_spec_rows(sess, &batch, pos, &mut rows).expect("speculative pass");
                    sess.tokens.push(next);
                    model.logits_from_hidden(sess, &rows[..model.cfg.n_embd]);
                    pend = Some(spec::Pending { draft, rows, a: 0, src, secs: t_draft.elapsed().as_secs_f64(), start: pos });
                    continue;
                }
            }
        }
        #[cfg(feature = "gpu")]
        if let Some(g) = gpu {
            match gpu_run::decode(model, g, sess, next, pos) {
                Ok(()) => {}
                Err(e) => {
                    sess.tokens.clear();
                    let _ = tx.blocking_send(sse_error(kind, "err_gpu_fail", &[&e], &format!("GPU failure: {e}"), None, None));
                    finish = "stop";
                    break;
                }
            }
            sess.tokens.push(next);
            continue;
        }
        let t_plain = Instant::now();
        bt.decode(model, sess, next, pos); // = model.forward(sess, next, pos, true), possibly shared with other requests
        if spec_on {
            let t = t_plain.elapsed().as_secs_f64();
            for g in [&mut gov, &mut hgov, &mut dgov, &mut fgov] {
                g.plain_pass(t);
            }
            if q35_head {
                model.q35_head_note_last(sess, pos);
            }
        }
        sess.tokens.push(next);
    }
    if let Some(p) = pend.take() {
        end_draft(model, sess, &p, q35_head);
        let g = match p.src {
            spec::Src::Model => &mut dgov,
            spec::Src::Lookup => &mut gov,
            spec::Src::Head => &mut hgov,
            spec::Src::Forced => &mut fgov,
        };
        g.outcome(p.draft.len(), p.a); // the request ended inside a draft: positions past `sess.tokens` are simply not valid
    }
    drop(awake); // the generation is over: the workers may park again before the report and the saving below
    if q35_head {
        model.q35_head_finish(sess);
    }
    let gen = t1.elapsed().as_secs_f32();
    // Diagnóstico por tipo de quantização (só com BURITI_DIAG=1); sempre zera os contadores.
    let diag = std::env::var_os("BURITI_DIAG").is_some();
    for (i, name) in gguf::Dtype::NAMES.iter().enumerate() {
        let ns = model::MV_NS[i].swap(0, Ordering::Relaxed);
        let by = model::MV_BYTES[i].swap(0, Ordering::Relaxed);
        if diag && ns > 0 {
            eprintln!("[native] diag: {name}: {:.2}s, {:.2} GB of weights, {:.2} GB/s", ns as f64 / 1e9, by as f64 / 1e9, by as f64 / ns as f64);
        }
    }
    // a77: the output head (the logits) apart from the other tensors of its format; its time and bytes are ALSO inside the line of the format above
    let (head_ns, head_by) = (model::HEAD_NS.swap(0, Ordering::Relaxed), model::HEAD_BYTES.swap(0, Ordering::Relaxed));
    if diag && head_ns > 0 {
        eprintln!("[native] diag: of which the output head (logits): {:.2}s, {:.2} GB of weights, {:.2} GB/s", head_ns as f64 / 1e9, head_by as f64 / 1e9, head_by as f64 / head_ns as f64);
    }
    let ph: Vec<f64> = model::PH_NS.iter().map(|p| p.swap(0, Ordering::Relaxed) as f64 / 1e9).collect();
    if diag {
        eprintln!("[native] diag: outside the multiplications: quantize activation {:.2}s, attention {:.2}s, silu {:.2}s, sampling {:.2}s, RoPE {:.2}s", ph[0], ph[1], ph[2], ph[3], ph[6]);
    }
    if finish != "cancelled" {
        // sobra do texto segurado: não era parada (se parou por um padrão, o `Stopper` já a descartou)
        let mut rest = stopper.flush();
        // gpt-oss: the call that closed the generation, or one the token limit cut (no closing mark: the parser refuses it and the text shows the cut)
        rest.push_str(&call_tail);
        if let Some(s) = muse_split.as_mut() {
            rest.push_str(&s.flush());
        }
        if let (Some(h), true) = (harmony.as_mut(), harmony_calls) {
            if let Some((header, body)) = h.cut_call() {
                rest.push_str(&crate::tools::harmony::cut_marker(&header, &body));
            }
        }
        let mut lp = tracker.as_mut().and_then(|t| t.finish(rest.len()));
        if !rest.is_empty() {
            let _ = tx.blocking_send(sse_logprobs(kind, &rest, None, None, lp.take()));
        }
        // prompt_tokens conta o prompt inteiro, inclusive o prefixo reaproveitado do KV cache (como a OpenAI)
        // A44: `common` is the prompt prefix that was NOT recomputed (KV cache, saved conversation, disk prefix, ring checkpoint); reported to API clients
        let _ = tx.blocking_send(sse_final(kind, finish, prompt.len(), generated, common, lp));
    }
    model::expert_card::end_of_answer(sess, prompt.len()); // a72: nothing without a card
    if let Some(c) = &conv {
        if let Some(s) = crate::convstate::snapshot(c, sess, lora_key, &model::expert_card::state_arch(model.prefix_arch(), sess)) {
            crate::convstate::save_later(c, s);
        }
    }
    eprintln!(
        "[native] prompt: {n_prefill} new tokens ({} reused) in {prefill:.1}s | generation: {generated} tokens in {gen:.1}s ({:.2} tok/s)",
        common,
        generated as f32 / gen.max(0.001)
    );
    let rep = spec::with_forced(spec::report(&gov, &hgov, &dgov, mtp_on, spec_on, gen, generated), &fgov);
    spec::publish(rep);
    #[cfg(test)]
    spec::record(&gov, &hgov, gen, generated);
    #[cfg(test)]
    spec::record_draft(&dgov);
    #[cfg(test)]
    forced_draft::record(&fgov, gen, generated);
    if dgov.drafts > 0 {
        let why = if dgov.too_slow { "; stopped: drafting was slower than plain decoding" } else { "" };
        eprintln!("[native] draft model: {} drafts, {} tokens proposed, {} accepted ({:.0}%){why}", dgov.drafts, dgov.proposed, dgov.accepted, 100.0 * dgov.accepted as f32 / dgov.proposed.max(1) as f32);
    }
    if gov.drafts > 0 {
        eprintln!("[native] speculative: {} drafts, {} tokens proposed, {} accepted ({:.0}%)", gov.drafts, gov.proposed, gov.accepted, 100.0 * gov.accepted as f32 / gov.proposed.max(1) as f32);
    }
    if fgov.drafts > 0 {
        eprintln!("[native] text forced by the grammar: {} drafts, {} tokens proposed, {} accepted ({:.0}%)", fgov.drafts, fgov.proposed, fgov.accepted, 100.0 * fgov.accepted as f32 / fgov.proposed.max(1) as f32);
    }
    if hgov.drafts > 0 {
        eprintln!("[native] multi-token prediction: {} drafts, {} tokens proposed, {} accepted ({:.0}%)", hgov.drafts, hgov.proposed, hgov.accepted, 100.0 * hgov.accepted as f32 / hgov.proposed.max(1) as f32);
    }
    if rep.stopped == "clock" && !dgov.too_slow {
        eprintln!("[native] speculative: held back by the clock, drafting cost more than it saved");
    }
}

/// A verified draft is over (a wrong guess, its end, or the end of the request): the state of the session goes back to the committed tokens and the
/// multi-token-prediction block gets the hidden rows of the committed ones. Returns the seconds it took.
fn end_draft(model: &Model, sess: &mut Session, p: &spec::Pending, q35_head: bool) -> f64 {
    let t = Instant::now();
    let to = sess.tokens.len();
    model.spec_rewind(sess, to);
    if q35_head {
        let rows = model::qwen35::mtp::committed_rows(p.a, p.draft.len() + 1);
        model.q35_head_note(sess, p.start, &p.rows[..rows * model.cfg.n_embd]);
    }
    t.elapsed().as_secs_f64()
}

// ---------------------------------------------------------------- amostragem

struct Rng(u64);

impl Rng {
    fn new() -> Self {
        let mut b = [0u8; 8];
        let _ = getrandom::fill(&mut b);
        Rng(u64::from_le_bytes(b) | 1)
    }
    /// Semente fixa: a mesma semente, prompt e parâmetros dão o mesmo texto (splitmix64 evita estado zero ou fraco).
    fn from_seed(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }
    /// xorshift64*
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let r = self.0.wrapping_mul(0x2545F4914F6CDD1D);
        (r >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Penalidades sobre os últimos tokens, como o llama.cpp: a de repetição vale UMA vez por token distinto (não por
/// ocorrência); frequência e presença usam a contagem de ocorrências na janela.
fn apply_penalties(logits: &mut [f32], recent: &[u32], p: &Sampling) {
    if recent.is_empty() || (p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0) {
        return;
    }
    let mut counts: Vec<(u32, u32)> = Vec::with_capacity(recent.len().min(64));
    for &t in recent {
        match counts.iter_mut().find(|(x, _)| *x == t) {
            Some(c) => c.1 += 1,
            None => counts.push((t, 1)),
        }
    }
    for (t, c) in counts {
        let Some(l) = logits.get_mut(t as usize) else { continue };
        if p.repeat_penalty != 1.0 {
            *l = if *l <= 0.0 { *l * p.repeat_penalty } else { *l / p.repeat_penalty };
        }
        *l -= c as f32 * p.frequency_penalty + p.presence_penalty;
    }
}

fn sample(logits: &mut [f32], recent: &[u32], p: Sampling, rng: &mut Rng) -> u32 {
    apply_penalties(logits, recent, &p);
    // a77: the greedy choice and the candidate list give the same answer as the old code for every input (`a77_dec::argmax`,
    // `a77_dec::top_k`; exactly equal logits included, for which the list falls back to the old code); `BURITI_SAMPLE_OLD=1` = the old code
    let old = a77_dec::switches().sample_old;
    if p.temperature <= 0.0 {
        return if old { a77_dec::argmax_old(logits) } else { a77_dec::argmax(logits) };
    }
    let k = a77_dec::k_of(p.top_k, logits.len());
    let idx: Vec<u32> = if old { a77_dec::top_k_old(logits, k) } else { a77_dec::top_k(logits, k) };

    // probabilidades com temperatura 1: é nelas que top-p e min-p cortam
    let max = logits[idx[0] as usize];
    let mut probs: Vec<f32> = idx.iter().map(|&i| (logits[i as usize] - max).exp()).collect();
    let sum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= sum);

    // top-p: mantém o menor conjunto cuja probabilidade acumulada alcança p
    let mut keep = probs.len();
    if p.top_p < 1.0 {
        let mut cum = 0.0;
        for (i, &pr) in probs.iter().enumerate() {
            cum += pr;
            if cum >= p.top_p {
                keep = i + 1;
                break;
            }
        }
    }
    // min-p: descarta quem tem menos que min_p da probabilidade do melhor candidato (sempre sobra ao menos um)
    if p.min_p > 0.0 {
        let thr = p.min_p * probs[0];
        keep = keep.min(probs[..keep].iter().take_while(|&&x| x >= thr).count().max(1));
    }

    // temperatura por último, só entre os candidatos que sobraram
    let weights: Vec<f32> = idx[..keep].iter().map(|&i| ((logits[i as usize] - max) / p.temperature).exp()).collect();
    let total: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * total;
    for (i, w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return idx[i];
        }
    }
    idx[keep - 1]
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    fn base() -> Sampling {
        Sampling { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
    }
    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, ..base() }
    }
    fn draws(logits: &[f32], p: Sampling, n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng::from_seed(seed);
        (0..n).map(|_| sample(&mut logits.to_vec(), &[], p, &mut rng)).collect()
    }

    #[test]
    fn repeat_penalty_applies_once_per_distinct_token() {
        // o token 0 aparece 3 vezes; por token distinto: 3.0 / 1.2 = 2.5 (> 2.0, ele continua o melhor).
        // Se a penalidade fosse por ocorrência: 3.0 / 1.2^3 = 1.74 e o token 1 (2.0) ganharia.
        let mut l = vec![3.0, 2.0, 0.0];
        let t = sample(&mut l, &[0, 0, 0], Sampling { repeat_penalty: 1.2, ..greedy() }, &mut Rng::from_seed(1));
        assert_eq!(t, 0);
        assert!((l[0] - 2.5).abs() < 1e-6, "{}", l[0]);
    }

    #[test]
    fn presence_and_frequency_penalties() {
        let run = |p: Sampling| sample(&mut vec![1.0, 0.9], &[0, 0], p, &mut Rng::from_seed(1));
        assert_eq!(run(greedy()), 0);
        assert_eq!(run(Sampling { presence_penalty: 0.5, ..greedy() }), 1); // 1.0 - 0.5 = 0.5 < 0.9
        assert_eq!(run(Sampling { frequency_penalty: 0.3, ..greedy() }), 1); // 1.0 - 2*0.3 = 0.4 < 0.9
        assert_eq!(run(Sampling { frequency_penalty: 0.04, ..greedy() }), 0); // 1.0 - 2*0.04 = 0.92 > 0.9
    }

    #[test]
    fn min_p_drops_unlikely_tokens() {
        let l = [5.0, 0.0, 0.0, 0.0];
        assert!(draws(&l, base(), 3000, 7).iter().any(|&t| t != 0), "sem min-p o controle tem de sortear outros tokens");
        assert!(draws(&l, Sampling { min_p: 0.5, ..base() }, 3000, 7).iter().all(|&t| t == 0));
    }

    #[test]
    fn temperature_comes_after_top_p() {
        // com T=1: p = 0.574 / 0.348 / 0.078 / 0.0005; top-p 0.6 mantém os DOIS primeiros.
        // Se a temperatura 0.3 viesse antes, o primeiro passaria de 0.6 sozinho e o token 1 nunca sairia.
        let l = [2.0, 1.5, 0.0, -5.0];
        let d = draws(&l, Sampling { top_p: 0.6, temperature: 0.3, ..base() }, 3000, 11);
        let n1 = d.iter().filter(|&&t| t == 1).count();
        assert!(n1 > 200 && n1 < 900, "token 1 saiu {n1} vezes (esperado ~16%)");
        assert!(d.iter().all(|&t| t <= 1), "tokens fora do top-p não podem sair");
    }

    #[test]
    fn top_k_limits_candidates() {
        let l = [1.0, 1.1, 0.9, 1.05];
        assert!(draws(&l, Sampling { top_k: 1, ..base() }, 500, 3).iter().all(|&t| t == 1));
        let d = draws(&l, Sampling { top_k: 2, ..base() }, 2000, 3);
        assert!(d.iter().all(|&t| t == 1 || t == 3) && d.contains(&1) && d.contains(&3));
    }

    #[test]
    fn seed_makes_sampling_reproducible() {
        let l: Vec<f32> = (0..50).map(|i| (i as f32 * 0.37).sin()).collect();
        let a = draws(&l, base(), 60, 42);
        assert_eq!(a, draws(&l, base(), 60, 42));
        assert_ne!(a, draws(&l, base(), 60, 43));
    }

    #[test]
    fn request_options_override_defaults() {
        let o = SamplingOpts { top_p: Some(0.5), top_k: Some(7), min_p: Some(0.1), repeat_penalty: Some(1.3), frequency_penalty: Some(0.2), presence_penalty: Some(0.1), seed: Some(9), logprobs: None, enable_thinking: None, truncate_history_thinking: None, reasoning_effort: None, think_limit: None, answer_now: None, adapters: None };
        let s = base().with(&o);
        assert_eq!((s.top_p, s.top_k, s.min_p, s.repeat_penalty, s.seed), (0.5, 7, 0.1, 1.3, Some(9)));
        assert_eq!((s.frequency_penalty, s.presence_penalty), (0.2, 0.1));
        let d = base().with(&SamplingOpts::default());
        assert_eq!((d.top_p, d.top_k, d.seed), (1.0, 0, None));
    }

    #[test]
    fn request_whose_client_left_while_waiting_never_runs() {
        let session = Mutex::new(Vec::<u32>::new());
        // cliente ainda conectado: roda
        let (tx, _rx) = mpsc::channel::<Bytes>(4);
        assert_eq!(with_session(&session, &tx, |s| { s.push(1); s.len() }), Some(1));
        // o cliente saiu (receptor derrubado) enquanto esperava a vez: `f` não pode rodar nem tocar na sessão
        let (tx, rx) = mpsc::channel::<Bytes>(4);
        drop(rx);
        let mut ran = false;
        assert_eq!(with_session(&session, &tx, |s| { ran = true; s.push(2); }), None);
        assert!(!ran);
        assert_eq!(*session.lock().unwrap(), vec![1]);
    }

    #[test]
    fn waiting_request_is_dropped_only_after_the_lock_is_won() {
        // simula a fila: a thread A segura a sessão; B espera; o cliente de B sai enquanto espera; ao liberar, B não roda
        let session = Arc::new(Mutex::new(0u32));
        let guard = session.lock().unwrap();
        let (tx, rx) = mpsc::channel::<Bytes>(4);
        let s2 = session.clone();
        let t = std::thread::spawn(move || with_session(&*s2, &tx, |s| { *s += 1; }));
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(rx);
        drop(guard);
        assert_eq!(t.join().unwrap(), None);
        assert_eq!(*session.lock().unwrap(), 0);
    }

    #[test]
    fn final_chunk_carries_usage_only_when_given() {
        let parse = |b: Bytes| serde_json::from_str::<serde_json::Value>(std::str::from_utf8(&b).unwrap().strip_prefix("data: ").unwrap().trim()).unwrap();
        let v = parse(sse_usage(Kind::Chat, "", Some("stop"), Some((12, 5))));
        assert_eq!(v["usage"], json!({ "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17 }));
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert!(parse(sse(Kind::Text, "x", None)).get("usage").is_none());
    }
}

#[cfg(test)]
mod trim_tests {
    use super::*;

    const STATUS: &str = "Name:\tburiti\nVmRSS:\t  300000 kB\nRssAnon:\t  204800 kB\nRssFile:\t   51200 kB\nRssShmem:\t       0 kB\n";

    #[test]
    fn status_lines_are_read_by_exact_key() {
        assert_eq!(status_kb(STATUS, "RssAnon"), Some(200 * 1024));
        assert_eq!(status_kb(STATUS, "RssFile"), Some(50 * 1024));
        assert_eq!(status_kb(STATUS, "VmRSS"), Some(300000));
        // a key that is only a prefix of another one must not match, and a missing key is None
        assert_eq!(status_kb(STATUS, "Rss"), None);
        assert_eq!(status_kb(STATUS, "RssHuge"), None);
        assert_eq!(status_kb("RssAnon:\tabc kB\n", "RssAnon"), None);
        assert_eq!(status_kb("RssAnon:\t12\n", "RssAnon"), None, "a line without the kB unit is not trusted");
    }

    #[test]
    fn only_the_value_one_disables_the_trim() {
        assert!(trim_disabled(Some("1")));
        assert!(!trim_disabled(None));
        assert!(!trim_disabled(Some("0")));
        assert!(!trim_disabled(Some("")));
    }

    #[test]
    fn trim_after_unload_is_harmless_and_noop_off_linux_gnu() {
        // free a big block first so that, on Linux/glibc, there is something to give back; the call must never panic
        drop(vec![1u8; 64 << 20]);
        let r = malloc_trim_now();
        #[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos")))]
        assert!(!r);
        let _ = r;
        release_heap_after_unload();
    }

    /// Probe that records when it is freed, to see the order of the fields of a struct that ends with the guard.
    struct Probe;
    impl Drop for Probe {
        fn drop(&mut self) {
            TRIM_LOG.with(|l| l.borrow_mut().push("free"));
        }
    }
    struct Holder {
        _model: Probe,
        _trim: TrimOnDrop,
    }

    #[test]
    fn the_heap_is_trimmed_after_the_last_owner_frees_the_model() {
        TRIM_LOG.with(|l| l.borrow_mut().clear());
        let h = Arc::new(Holder { _model: Probe, _trim: TrimOnDrop });
        let late = h.clone(); // a request or the warm-up thread still holds the model after stop()
        drop(h);
        assert!(TRIM_LOG.with(|l| l.borrow().is_empty()), "nothing is freed while an owner is left");
        drop(late);
        let log = TRIM_LOG.with(|l| l.borrow().clone());
        assert_eq!(log, vec!["free", "trim"], "the trim must come after the memory is freed (a field order that trims first trims nothing)");
    }

    #[test]
    fn loaded_ends_with_the_trim_guard() {
        // the guard only works as the LAST field of `Loaded`; a field added after it would be freed after the trim
        let src = include_str!("mod.rs").replace("\r\n", "\n");
        let at = src.find("struct Loaded {").expect("struct Loaded");
        let body = &src[at..];
        let end = body.find("\n}\n").expect("end of struct");
        let last = body[..end].lines().rev().find(|l| !l.trim().is_empty()).unwrap().trim();
        assert_eq!(last, "_trim: TrimOnDrop,");
    }

    #[test]
    fn the_unload_trim_function_exists_and_returns_on_every_platform() {
        // cannot prove a release on this machine: it only has to exist, return and never panic (macOS: malloc_zone_pressure_relief)
        let _ = malloc_trim_now();
        TRIM_LOG.with(|l| l.borrow_mut().clear());
        release_heap_after_unload();
        assert_eq!(TRIM_LOG.with(|l| l.borrow().clone()), vec!["trim"]);
    }

    #[test]
    fn vm_info_fields_are_read_from_their_offsets() {
        let mut w = [0u64; 24];
        w[2] = 700 << 20; // resident_size at byte 16
        w[10] = 300 << 20; // reusable at byte 80
        w[18] = 150 << 20; // phys_footprint at byte 144
        let v = parse_vm_info(&w, 24).unwrap();
        assert_eq!(v, VmInfo { resident: 700 << 20, reusable: 300 << 20, footprint: 150 << 20 });
        assert!(v.describe().contains("resident 700 MiB") && v.describe().contains("phys_footprint 150 MiB"));
        assert_eq!(parse_vm_info(&w, 18), None, "a short answer from the kernel is not trusted");
        assert_eq!(parse_vm_info(&w[..10], 24), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn resident_split_is_readable_on_linux() {
        let (anon, file) = resident_split_mib().expect("/proc/self/status");
        assert!(anon > 0 && file > 0);
    }
}
