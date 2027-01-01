//! The steps of the battery and what they share: the context (the server's own state, an HTTP client for the loopback calls, the stop flag)
//! and the small calls every step uses (a chat with log-probabilities, a streamed speed sample, starting and stopping an engine).
//!
//! The steps talk to the program the way a user's editor does, over `127.0.0.1` with the API key, so what they measure is what a user gets.
//! Nothing here touches the saved settings file: the battery changes the settings IN MEMORY only (`start_model`), so a crash or a kill of the
//! program in the middle leaves the user's `settings.json` as it was.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{golden::Tok, job::Job};
use crate::{config::Settings, report::Private, server::{active, Shared}};

pub mod api;
pub mod bigger;
pub mod checks;
pub mod child;
pub mod doors;
pub mod embed;
pub mod extra;
pub mod gpu;
pub mod llama;
pub mod machine;
pub mod memory;
pub mod mlx;
pub mod model;
pub mod speech;
pub mod speed;
pub mod speed_hooks;
mod speed_machine;
pub mod tasks;
pub mod train;
pub mod translate;
pub mod variants;
pub mod video;

pub type R<T> = Result<T, String>;
pub const STOPPED: &str = "stopped by the user";
pub fn is_stop(e: &str) -> bool {
    e == STOPPED
}

pub const CHAT_TIMEOUT: Duration = Duration::from_secs(900);
pub const ENGINE_TIMEOUT: Duration = Duration::from_secs(900);
pub const SHORT_TIMEOUT: Duration = Duration::from_secs(120);

/// A text of about 250 tokens: the prompt of the speed samples (the prefill is timed on it).
pub const SPEED_TEXT: &str = "Read the following notes and summarise them in three short sentences. Notes: A small town on a river decided to build a library in the old railway station. \
The council asked the residents what they wanted inside. Some wanted many books for children, others wanted quiet rooms to study, and a few asked for a workshop where \
people could repair bicycles and radios. The station had a large hall with high windows, a ticket office that could become a reading corner, and a platform that was \
perfect for a small market on Saturdays. The architect suggested using the old timber for the shelves, and the school offered to paint a map of the region on one wall. \
The budget was small, so the work was split into three phases: first the roof and the windows, then the shelves and the heating, and finally the workshop and the market. \
Volunteers promised to help on weekends, and a local bakery offered to sell coffee and bread at the entrance. The mayor said that the library should open before the \
next winter, because the town wanted a warm place where neighbours could meet, read and learn together.";

/// The prompt of speed round `round` (from 0). The round number comes first, so that apart from the chat template's own first tokens
/// no round (and no earlier request of the battery) shares a prefix with it that an engine could take from its cache.
pub fn speed_prompt(round: usize) -> String {
    format!("{}. {}", round + 1, SPEED_TEXT)
}

/// The `threads` setting that makes llama-server use as many threads as the own engine. Left at 0, llama-server picks the physical
/// cores and the own engine every thread of the CPU, and the two speeds would not be measured alike.
pub fn same_threads(configured: u32) -> u32 {
    if plant_hmspeed(3) {
        return configured;
    }
    crate::parallel::engine_threads(configured) as u32
}

/// Where a request goes: the program itself, a child instance or llama.cpp's own server.
#[derive(Clone, Debug)]
pub struct Target {
    pub base: String,
    /// the API key (`Authorization: Bearer`); llama.cpp's server needs none
    pub key: Option<String>,
}

pub struct Resp {
    pub status: u16,
    pub text: String,
    pub json: Option<Value>,
    pub secs: f64,
}

pub struct Chat {
    pub tokens: Vec<Tok>,
    pub content: String,
    pub prompt_tokens: Option<u64>,
    pub finish: Option<String>,
}

/// One timed streamed answer.
#[derive(Clone, Debug)]
pub struct Speed {
    pub prompt_tokens: u64,
    pub gen_tokens: u64,
    pub ttft_s: f64,
    /// when the last piece of text arrived: generation is timed up to here, so that nothing a server does after its last token counts
    pub last_s: f64,
    pub total_s: f64,
    /// how many streamed pieces of text arrived: far fewer than `gen_tokens` means the server holds text back or sends it in bursts, and the
    /// time between the first and the last piece is then not a clean generation time (A34-MEM-4)
    pub pieces: u64,
}

impl Speed {
    /// "N tokens generated in S s (P text pieces)": the part of the line of the report for one round, the same for every engine.
    pub fn round_line(&self) -> String {
        format!("{} tokens generated in {:.2} s ({} text pieces)", self.gen_tokens, self.last_s - self.ttft_s, self.pieces)
    }

    pub fn prefill_tps(&self) -> Option<f64> {
        (self.ttft_s > 0.0 && self.prompt_tokens > 0).then(|| self.prompt_tokens as f64 / self.ttft_s)
    }
    pub fn gen_tps(&self) -> Option<f64> {
        let end = if plant_hmspeed(2) { self.total_s } else { self.last_s };
        let dt = end - self.ttft_s;
        (self.gen_tokens >= 8 && dt > 0.0).then(|| (self.gen_tokens - 1) as f64 / dt)
    }
}

pub fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

pub struct Ctx {
    pub st: Shared,
    pub job: Arc<Job>,
    pub http: reqwest::Client,
    pub key: String,
    pub private: Private,
    /// scratch folder of this job (a child instance lives here); deleted when the job ends
    pub tmp: PathBuf,
}

impl Ctx {
    pub fn me(&self) -> Target {
        Target { base: format!("http://127.0.0.1:{}", self.st.port), key: Some(self.key.clone()) }
    }

    /// One request, cut short by a stop. The body of an error answer is kept (cut) so that a step can say what the program answered.
    pub async fn call(&self, t: &Target, method: reqwest::Method, path: &str, body: Option<Value>, timeout: Duration) -> R<Resp> {
        let mut rb = self.http.request(method, format!("{}{}", t.base, path)).timeout(timeout);
        if let Some(k) = &t.key {
            rb = rb.header("Authorization", format!("Bearer {k}"));
        }
        if let Some(b) = body {
            rb = rb.json(&b);
        }
        let t0 = Instant::now();
        let fut = async {
            let r = rb.send().await.map_err(|e| e.to_string())?;
            let status = r.status().as_u16();
            let text = r.text().await.map_err(|e| e.to_string())?;
            Ok::<_, String>((status, text))
        };
        match self.job.or_stop(fut).await {
            None => Err(STOPPED.to_string()),
            Some(Err(e)) => Err(e),
            Some(Ok((status, text))) => Ok(Resp { status, json: serde_json::from_str(&text).ok(), text, secs: t0.elapsed().as_secs_f64() }),
        }
    }

    pub async fn post(&self, t: &Target, path: &str, body: Value, timeout: Duration) -> R<Resp> {
        self.call(t, reqwest::Method::POST, path, Some(body), timeout).await
    }

    pub async fn get(&self, t: &Target, path: &str, timeout: Duration) -> R<Resp> {
        self.call(t, reqwest::Method::GET, path, None, timeout).await
    }

    /// A chat with log-probabilities (greedy). `extra` fields are merged into the body (sampler settings of the comparison with llama.cpp).
    pub async fn chat(&self, t: &Target, text: &str, n_tokens: u32, top: u32, extra: Option<Value>) -> R<Chat> {
        let mut body = json!({ "messages": [{ "role": "user", "content": text }], "max_tokens": n_tokens, "temperature": 0, "logprobs": true, "top_logprobs": top, "stream": false });
        merge(&mut body, extra);
        let r = self.post(t, "/v1/chat/completions", body, CHAT_TIMEOUT).await?;
        let Some(j) = r.json.as_ref().filter(|_| r.status == 200) else {
            return Err(format!("status {}: {}", r.status, clip(&r.text, 160)));
        };
        let ch = &j["choices"][0];
        let tokens = super::golden::tokens_of_choice(ch);
        if tokens.is_empty() {
            return Err("no log-probabilities came back".to_string());
        }
        Ok(Chat { tokens, content: ch["message"]["content"].as_str().unwrap_or("").to_string(), prompt_tokens: j["usage"]["prompt_tokens"].as_u64(), finish: ch["finish_reason"].as_str().map(str::to_string) })
    }

    /// A streamed answer, timed: first token (prefill) and the rest (generation), with the token counts of the final usage block.
    pub async fn speed_round(&self, t: &Target, prompt: &str, max_tokens: u32, extra: Option<Value>) -> R<Speed> {
        let mut body = json!({ "messages": [{ "role": "user", "content": prompt }], "max_tokens": max_tokens, "temperature": 0, "stream": true, "stream_options": { "include_usage": true } });
        merge(&mut body, extra);
        let mut rb = self.http.post(format!("{}/v1/chat/completions", t.base)).timeout(CHAT_TIMEOUT).json(&body);
        if let Some(k) = &t.key {
            rb = rb.header("Authorization", format!("Bearer {k}"));
        }
        let t0 = Instant::now();
        let fut = async {
            let mut r = rb.send().await.map_err(|e| e.to_string())?;
            if r.status().as_u16() != 200 {
                return Err(format!("status {}", r.status().as_u16()));
            }
            let (mut buf, mut ttft, mut last, mut usage, mut pieces) = (String::new(), None::<f64>, 0.0f64, (0u64, 0u64), 0u64);
            while let Some(c) = r.chunk().await.map_err(|e| e.to_string())? {
                buf.push_str(&String::from_utf8_lossy(&c));
                while let Some(p) = buf.find("\n\n") {
                    let block: String = buf.drain(..p + 2).collect();
                    for line in block.lines() {
                        let Some(d) = line.strip_prefix("data:") else { continue };
                        let Ok(v) = serde_json::from_str::<Value>(d.trim()) else { continue };
                        if has_text(&v["choices"][0]["delta"]) {
                            last = t0.elapsed().as_secs_f64();
                            ttft.get_or_insert(last);
                            if !(cfg!(test) && std::env::var("BURITI_PLANT_A34_MEM").is_ok_and(|v| v == "5")) {
                                pieces += 1; // planted (A34-MEM=5, tests only): the pieces are not counted
                            }
                        }
                        if v["usage"]["completion_tokens"].is_u64() {
                            usage = (v["usage"]["prompt_tokens"].as_u64().unwrap_or(0), v["usage"]["completion_tokens"].as_u64().unwrap_or(0));
                        }
                    }
                }
            }
            let total = t0.elapsed().as_secs_f64();
            // no first token seen: there is no time to first token, so neither speed can be told apart
            let Some(ttft) = ttft else { return Err("no text came back in the stream".to_string()) };
            Ok(Speed { prompt_tokens: usage.0, gen_tokens: usage.1, ttft_s: ttft, last_s: last, total_s: total, pieces })
        };
        match self.job.or_stop(fut).await {
            None => Err(STOPPED.to_string()),
            Some(r) => r,
        }
    }

    // ---- the engine of this program

    /// Stops both engines and forgets any fall back (what `POST /api/engine/stop` does).
    pub async fn stop_engine(&self) {
        crate::fallback::clear(&self.st.engines);
        crate::resident::unload_all(&self.st).await;
        self.st.engines.llama.stop().await;
        self.st.engines.native.stop().await;
    }

    /// Puts `s` in the settings IN MEMORY (never saved), starts the engine and waits until it is ready. A stop ends the wait and unloads.
    /// Returns the seconds the load took.
    pub async fn start_model(&self, s: Settings, timeout: Duration) -> R<f64> {
        self.stop_engine().await;
        *self.st.settings.write().await = s.clone();
        let t0 = Instant::now();
        match self.job.or_stop(crate::fallback::start(&self.st.engines, &self.st.paths, &s)).await {
            None => {
                self.stop_engine().await;
                return Err(STOPPED.to_string());
            }
            Some(Err(e)) => return Err(crate::errcode::english(&e)),
            Some(Ok(())) => {}
        }
        loop {
            let status = active(&self.st).await.status().await;
            match status.state {
                "ready" => return Ok(t0.elapsed().as_secs_f64()),
                "error" => return Err(status.message.map(|m| crate::errcode::english(&m)).unwrap_or_else(|| "the engine reported an error".to_string())),
                "stopped" if t0.elapsed() > Duration::from_secs(8) => return Err("the engine stopped while loading".to_string()),
                _ => {}
            }
            if t0.elapsed() > timeout {
                self.stop_engine().await;
                return Err("the model did not load in time".to_string());
            }
            if self.job.sleep(Duration::from_millis(500)).await {
                self.stop_engine().await;
                return Err(STOPPED.to_string());
            }
        }
    }

    /// Resident memory of this program and its engine child, in MB.
    pub async fn rss_mb(&self) -> u64 {
        let mut pids = vec![sysinfo::Pid::from_u32(std::process::id())];
        pids.extend(active(&self.st).await.child_pid().await.map(sysinfo::Pid::from_u32));
        let mut sys = sysinfo::System::new();
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        pids.iter().filter_map(|p| sys.process(*p)).map(|p| p.memory()).sum::<u64>() / 1_048_576
    }
}

pub fn clip(s: &str, n: usize) -> String {
    let one: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    one.chars().take(n).collect()
}

/// Does this delta of a streamed answer carry generated text? llama-server sends the thinking of a model that thinks aloud (Qwen3...)
/// as `reasoning_content`, not as `content`: both count, or a 48-token answer that is all thinking never has a "first token".
fn has_text(delta: &Value) -> bool {
    let full = |k: &str| delta[k].as_str().is_some_and(|s| !s.is_empty());
    full("content") || (full("reasoning_content") && !plant_hmspeed(1))
}

/// Test-only, `BURITI_PLANT_A27_HMSPEED=<n>`: 1 ignores `reasoning_content` again (the defect of the first battery run), 2 times the
/// generation up to the end of the stream, 3 leaves llama-server its own thread count. Never true outside tests.
fn plant_hmspeed(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_HMSPEED").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only, `BURITI_PLANT_A75_HM=<n>`, read once per process (round a75: what the report of a real Apple M5 with 0.9.11 changed):
/// 1 the digest of a row of "Fastest settings" comes from its first run while the comparison comes from another one, 2 runs of one setting
/// that do not agree with each other are not reported, 3 the row "NEON attention without the runtime check" is not measured, 4 the memory after
/// an unload is a finding whenever it is above the level before the load (no growth asked for), 5 a level that keeps rising is not a finding,
/// 6 an engine line that says "switched off" does not make the model's block a finding, 7 the report gives the configured number of threads
/// when the engine's log says it chose another one, 8 an engine line that changed while a model ran is not noticed. Never true outside tests.
pub(crate) fn a75_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A75_HM").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

fn merge(body: &mut Value, extra: Option<Value>) {
    if let (Some(b), Some(Value::Object(e))) = (body.as_object_mut(), extra) {
        for (k, v) in e {
            b.insert(k, v);
        }
    }
}

/// The settings of a battery run: the saved ones with the engine, processor and model of the run, and no idle unload (the battery
/// must not lose its model between two steps). Kept in memory only.
pub fn run_settings(saved: &Settings, kind: &str, processor: &str, model: &str, model_path: &str) -> Settings {
    let mut s = saved.clone();
    s.engine_kind = kind.to_string();
    s.processor = processor.to_string();
    s.model = model.to_string();
    s.model_path = model_path.to_string();
    s.gpu_layers = 0;
    s.native_gpu_layers = 0; // the own engine decides (a number the user chose would divide the model in the GPU step); ignored on the CPU
    s.idle_unload = "never".to_string();
    s.idle_models = Default::default();
    s.lora = Vec::new();
    s.fim_model = String::new();
    s.fim_model_path = String::new();
    s.draft_model = String::new(); // the battery measures the model alone
    s
}
