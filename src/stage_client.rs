//! The OWNER side of a model split between computers: `RemoteStage` talks to the stage service of a helper (`stage_service.rs`) with the
//! pair token and has the same call shape as a local `Stage` (`forward(input, start, want_logits)`), so the orchestrator
//! (`pipeline_run.rs`) treats both the same way (ROADMAP item 77, round a23).
//!
//! Timeouts: every call has one (`timeout`, default 300 s for a prefill chunk on a slow helper; tests use seconds).
//!
//! Retries and idempotency: a `forward` call carries `seq`, the number of the call in this session (1, 2, 3...). The helper executes a
//! given `seq` ONCE and keeps its answer; a second request with the same `seq` gets the stored answer back (header
//! `x-stage-replayed: 1`) and never runs the layers again. So the client may repeat a call whose answer was lost (connection cut,
//! timeout, a damaged body that fails the checksum, a 502/503/504 from something in between) with the SAME `seq` and the KV cache of the
//! helper sees the batch exactly once. Only those cases are retried (at most `retries` times); a refusal from the helper (4xx) is not.
//! After the retries are used up the error names the machine.
//!
//! The token is the paired token of this device on that helper. It is never written to a log, an error or any answer.

use std::time::Duration;

use serde_json::{json, Value};

use crate::{
    errcode::{coded_owned, english},
    native::model::stage::{decode_hidden, encode_hidden, StageIn, StageOut},
    stage_service::MAX_CALL_TOKENS,
};

/// Where a helper is and the token that pairs this computer with it.
#[derive(Clone)]
pub struct RemoteSpec {
    /// what the screens call the machine (never empty)
    pub name: String,
    /// `http://192.168.1.20:8421`
    pub base: String,
    /// the paired token of this device on that helper (never shown, never logged)
    pub token: String,
}

impl std::fmt::Debug for RemoteSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RemoteSpec({} at {})", self.name, self.base)
    }
}

/// Why a stage call failed. `message()` is the text for the screen (a coded error: the interface translates it).
#[derive(Debug, Clone, PartialEq)]
pub enum StageErr {
    /// the helper does not know the session (expired, closed, or the helper restarted)
    Gone(String),
    /// the machine did not answer, or answered garbage, after the retries
    Machine { name: String, why: String },
    /// the helper answered with a refusal (memory, hash, out of order...); `message` is its own error text
    Refused { name: String, message: String },
    /// a mistake on this side (wrong kind of input, a local stage that failed, a plan that does not fit)
    Local(String),
}

impl StageErr {
    pub fn machine(&self) -> Option<&str> {
        match self {
            StageErr::Gone(n) | StageErr::Machine { name: n, .. } | StageErr::Refused { name: n, .. } => Some(n.as_str()),
            StageErr::Local(_) => None,
        }
    }

    /// The error as the coded text the interface translates.
    pub fn message(&self) -> String {
        match self {
            StageErr::Gone(n) => coded_owned("err_stage_helper_gone", vec![n.clone()], format!("The computer {n} no longer has its part of the model (it was restarted or the session expired). Start the split again.")),
            StageErr::Machine { name, .. } => coded_owned("err_stage_lost", vec![name.clone()], format!("The computer {name} stopped answering, so the answer was stopped. Check that it is on and on the network, then start the split again.")),
            StageErr::Refused { name, message } => coded_owned("err_stage_remote", vec![name.clone(), message.clone()], format!("The computer {name} refused the work: {}", english(message))),
            StageErr::Local(m) => coded_owned("err_stage_local", vec![m.clone()], format!("The model could not run across the computers: {}", english(m))),
        }
    }
}

impl std::fmt::Display for StageErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", english(&self.message()))
    }
}

/// Test-only planted defects (`BURITI_PLANT_A23_STAGECLIENT=<n>`). Always false in the program.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_STAGECLIENT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

fn http() -> Result<reqwest::Client, StageErr> {
    reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).user_agent("buriti-stage").build().map_err(|e| StageErr::Local(e.to_string()))
}

/// The paired token of a helper from its PIN (the door of any browser). Errors are coded and say what to do.
pub async fn pair(addr: &str, pin: &str) -> Result<String, String> {
    let client = reqwest::Client::builder().no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_secs(8)).user_agent("buriti-stage").build().map_err(|e| e.to_string())?;
    let r = client.post(format!("http://{addr}/api/lan/pair")).json(&json!({ "pin": pin })).send().await.map_err(|_| coded_owned("err_linktest_unreachable", vec![addr.to_string()], format!("The other computer at {addr} did not answer in time.")))?;
    match r.status().as_u16() {
        200 => {}
        401 => return Err(crate::errcode::coded("err_linktest_pin", &[], "The PIN shown on the other computer is wrong.")),
        429 => return Err(crate::errcode::coded("err_linktest_locked", &[], "The other computer locked pairing after wrong PINs. Wait 30 seconds.")),
        503 => return Err(crate::errcode::coded("err_linktest_full", &[], "Too many devices are connected to the other computer. Disconnect one in its network window.")),
        403 => return Err(coded_owned("err_linktest_off", vec![addr.to_string()], format!("The network access is off on the computer at {addr}. Switch it on there first."))),
        _ => return Err(coded_owned("err_linktest_notburiti", vec![addr.to_string()], format!("The computer at {addr} answered, but it does not look like Buriti with the network access on."))),
    }
    let v: Value = r.json().await.map_err(|_| coded_owned("err_linktest_notburiti", vec![addr.to_string()], format!("The computer at {addr} answered, but it does not look like Buriti with the network access on.")))?;
    v["token"].as_str().filter(|t| !t.is_empty()).map(str::to_string).ok_or_else(|| coded_owned("err_linktest_notburiti", vec![addr.to_string()], format!("The computer at {addr} answered, but it does not look like Buriti with the network access on.")))
}

/// What a helper says about itself (`GET /api/stage/info`), with the round trip of that very call.
pub async fn info(spec: &RemoteSpec, timeout: Duration) -> Result<(Value, f64), StageErr> {
    let t0 = std::time::Instant::now();
    let r = http()?.get(format!("{}/api/stage/info", spec.base)).header("X-Buriti-Token", &spec.token).timeout(timeout).send().await;
    let rtt = t0.elapsed().as_secs_f64() * 1000.0;
    let r = r.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
    if !r.status().is_success() {
        return Err(StageErr::Refused { name: spec.name.clone(), message: r.text().await.unwrap_or_default() });
    }
    let v = r.json::<Value>().await.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
    Ok((v, rtt))
}

/// One tiny call to the helper (the round trip, in milliseconds).
pub async fn ping(spec: &RemoteSpec, timeout: Duration) -> Result<f64, StageErr> {
    let t0 = std::time::Instant::now();
    let r = http()?.get(format!("{}/api/linktest/ping", spec.base)).header("X-Buriti-Token", &spec.token).timeout(timeout).send().await.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
    if !r.status().is_success() {
        return Err(StageErr::Refused { name: spec.name.clone(), message: r.text().await.unwrap_or_default() });
    }
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

/// Download speed from the helper in Mbit/s (the median of two reads of the link-test probe, 256 KB each). The token pairs this call too.
pub async fn throughput(spec: &RemoteSpec, timeout: Duration) -> Result<f64, StageErr> {
    let client = http()?;
    let mut v = Vec::new();
    for _ in 0..2 {
        let t0 = std::time::Instant::now();
        let r = client.get(format!("{}/api/linktest/down?bytes={}", spec.base, crate::linktest::PROBE_BYTES)).header("X-Buriti-Token", &spec.token).timeout(timeout).send().await.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
        if !r.status().is_success() {
            return Err(StageErr::Refused { name: spec.name.clone(), message: r.text().await.unwrap_or_default() });
        }
        let b = r.bytes().await.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
        v.push(crate::linktest::mbps(b.len(), t0.elapsed().as_secs_f64()));
    }
    Ok(crate::linktest::median(&v))
}

/// One open stage session on a helper.
pub struct RemoteStage {
    pub spec: RemoteSpec,
    client: reqwest::Client,
    handle: tokio::runtime::Handle,
    session: String,
    seq: u64,
    pub lo: usize,
    pub hi: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub first: bool,
    pub last: bool,
    pub timeout: Duration,
    pub retries: usize,
    /// calls repeated because the answer was lost or damaged (status screens and tests)
    pub retried: usize,
}

impl RemoteStage {
    /// Opens the layers `[lo, hi)` of the catalog model `model_id` (the helper checks the SHA-256) on the helper.
    #[allow(clippy::too_many_arguments)]
    pub async fn open(spec: RemoteSpec, model_id: &str, sha256: &str, lo: usize, hi: usize, ctx: usize, q8: bool, open_timeout: Duration) -> Result<RemoteStage, StageErr> {
        let client = http()?;
        let r = client
            .post(format!("{}/api/stage/open", spec.base))
            .header("X-Buriti-Token", &spec.token)
            .timeout(open_timeout)
            .json(&json!({ "model": model_id, "sha256": sha256, "lo": lo, "hi": hi, "ctx": ctx, "q8": q8 }))
            .send()
            .await
            .map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
        if !r.status().is_success() {
            return Err(StageErr::Refused { name: spec.name.clone(), message: r.text().await.unwrap_or_default() });
        }
        let v: Value = r.json().await.map_err(|e| StageErr::Machine { name: spec.name.clone(), why: e.without_url().to_string() })?;
        let num = |k: &str| v[k].as_u64().map(|n| n as usize);
        let (Some(session), Some(n_layer), Some(n_embd), Some(n_vocab)) = (v["session"].as_str().map(str::to_string), num("n_layer"), num("n_embd"), num("n_vocab")) else {
            return Err(StageErr::Machine { name: spec.name, why: "the answer of the open call is not what a stage helper sends".into() });
        };
        Ok(RemoteStage {
            spec,
            client,
            handle: tokio::runtime::Handle::current(),
            session,
            seq: 0,
            lo,
            hi,
            n_layer,
            n_embd,
            n_vocab,
            first: v["first"].as_bool().unwrap_or(lo == 0),
            last: v["last"].as_bool().unwrap_or(false),
            timeout: Duration::from_secs(300),
            retries: 2,
            retried: 0,
        })
    }

    /// The id of the session on the helper (tests and status screens).
    pub fn session_id(&self) -> &str {
        &self.session
    }

    /// Runs the batch on the helper (async). The same `seq` is reused for every repeat of this call.
    pub async fn forward_async(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        let name = self.spec.name.clone();
        let (kind, body): (&str, Vec<u8>) = match input {
            StageIn::Tokens(t) => {
                if t.is_empty() || t.len() > MAX_CALL_TOKENS {
                    return Err(StageErr::Local(format!("a stage call takes 1 to {MAX_CALL_TOKENS} tokens, not {}", t.len())));
                }
                ("tokens", t.iter().flat_map(|x| x.to_le_bytes()).collect())
            }
            StageIn::Hidden(h) => {
                if h.is_empty() || h.len() % self.n_embd != 0 || h.len() / self.n_embd > MAX_CALL_TOKENS {
                    return Err(StageErr::Local(format!("a hidden batch of {} values does not fit a call of up to {MAX_CALL_TOKENS} vectors of {}", h.len(), self.n_embd)));
                }
                ("hidden", encode_hidden(h.len() / self.n_embd, self.n_embd, h).map_err(StageErr::Local)?)
            }
        };
        self.seq += 1;
        let mut attempt = 0usize;
        loop {
            // the SAME number on every repeat of this call (planted bug 1: a repeat gets a new number, so the helper would run it twice)
            let seq = if plant(1) { self.seq + attempt as u64 } else { self.seq };
            let url = format!("{}/api/stage/forward?session={}&start={start}&seq={seq}&logits={}&kind={kind}", self.spec.base, self.session, u8::from(want_logits));
            let why = match self.client.post(&url).header("X-Buriti-Token", &self.spec.token).timeout(self.timeout).body(body.clone()).send().await {
                Ok(r) => {
                    let status = r.status().as_u16();
                    let out = r.headers().get("x-stage-out").and_then(|h| h.to_str().ok()).map(str::to_string);
                    match r.bytes().await {
                        Err(e) => format!("the answer was cut: {}", e.without_url()),
                        Ok(b) if status == 200 => match self.parse(out.as_deref(), &b) {
                            Ok(o) => return Ok(o),
                            Err(e) => format!("the answer was damaged: {e}"),
                        },
                        Ok(_) if matches!(status, 502..=504) => format!("a gateway answered {status}"),
                        Ok(b) => {
                            let text = String::from_utf8_lossy(&b).to_string();
                            return Err(if status == 410 || status == 404 { StageErr::Gone(name) } else { StageErr::Refused { name, message: text } });
                        }
                    }
                }
                Err(e) => e.without_url().to_string(),
            };
            if attempt >= self.retries {
                return Err(StageErr::Machine { name, why });
            }
            attempt += 1;
            self.retried += 1;
            tokio::time::sleep(Duration::from_millis(150 * attempt as u64)).await;
        }
    }

    fn parse(&self, out: Option<&str>, b: &[u8]) -> Result<StageOut, String> {
        match out {
            Some("hidden") => decode_hidden(b, self.n_embd, MAX_CALL_TOKENS).map(|(_, h)| StageOut::Hidden(h)),
            Some("logits") => decode_hidden(b, self.n_vocab, 1).map(|(_, l)| StageOut::Logits(l)),
            Some("done") if b.is_empty() => Ok(StageOut::Done),
            _ => Err("it is not a stage answer".into()),
        }
    }

    /// The blocking form, for the generation thread (a `spawn_blocking` thread: never call it on a runtime worker).
    pub fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        let h = self.handle.clone();
        h.block_on(self.forward_async(input, start, want_logits))
    }

    /// Closes the session on the helper (best effort, short timeout).
    pub async fn close_async(&mut self) {
        let _ = self.client.post(format!("{}/api/stage/close", self.spec.base)).header("X-Buriti-Token", &self.spec.token).timeout(Duration::from_secs(5)).json(&json!({ "session": self.session })).send().await;
    }

    pub fn close(&mut self) {
        let h = self.handle.clone();
        h.block_on(self.close_async());
    }
}
