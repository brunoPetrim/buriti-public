//! The protocol above a transport. Both eras of the specification are spoken:
//! - 2026-07-28 ("modern"): no session; every request carries its version, client name and capabilities in `_meta`; the version is asked with
//!   `server/discover`;
//! - 2025-11-25 and earlier ("legacy"): `initialize`, then `notifications/initialized`.
//! The era is found the way the specification says (basic/versioning, "Backward Compatibility"): `server/discover` first, and `initialize` when the answer is
//! not one of the errors of the newer protocol. We declare NO capability, so a server may not ask us for sampling, elicitation or roots, and is refused if
//! it does.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use serde_json::{json, Value};

use super::{
    clean, plant,
    wire::{Fail, Meta, Transport},
    CallOutput,
};
use crate::errcode::coded;

pub const MODERN: [&str; 1] = ["2026-07-28"];
pub const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

#[cfg(not(test))]
const PROBE_LIMIT: Duration = Duration::from_secs(15);
#[cfg(test)]
const PROBE_LIMIT: Duration = Duration::from_millis(1500);
/// A package runner may download the server before it answers.
const START_LIMIT: Duration = Duration::from_secs(90);
#[cfg(not(test))]
pub const CALL_LIMIT: Duration = Duration::from_secs(120);
#[cfg(test)]
pub const CALL_LIMIT: Duration = Duration::from_secs(3);
const LIST_LIMIT: Duration = Duration::from_secs(30);
pub const MAX_TOOLS: usize = 200;
const MAX_PAGES: usize = 20;
/// The text of one result that goes on to the page or the model.
pub const MAX_RESULT: usize = 32_000;

/// One tool as we keep it.
#[derive(Clone, Debug)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub schema: Value,
    pub fingerprint: String,
    /// parameters repeated in headers (Streamable HTTP)
    pub headers: Vec<(Vec<String>, String)>,
}

/// The tools of a server and the ones left out, with the reason.
#[derive(Default, Debug)]
pub struct Listing {
    pub tools: Vec<Tool>,
    pub skipped: Vec<(String, &'static str)>,
}

#[derive(Clone, Debug)]
struct Era {
    modern: bool,
    version: String,
    has_tools: bool,
    server: String,
}

pub struct Client {
    t: Arc<dyn Transport>,
    next: AtomicU64,
    era: Mutex<Era>,
}

/// The error of a failed request, for the page and for the agent.
pub fn coded_fail(f: &Fail) -> String {
    match f {
        Fail::Timeout => coded("err_mcp_timeout", &[], "The MCP server did not answer in time."),
        Fail::Stopped => coded("err_mcp_stopped", &[], "Stopped."),
        Fail::Closed => coded("err_mcp_closed", &[], "The MCP server is not connected any more. Its last messages are on its card."),
        Fail::TooBig => coded("err_mcp_big", &[], "The MCP server sent more data than Buriti accepts, so it was disconnected or the answer was dropped."),
        Fail::Auth(c) => coded("err_mcp_auth", &[&c.to_string()], format!("The MCP server refused the access ({c}). Check the token in the headers. Signing in with OAuth is not supported yet.")),
        Fail::Redirect => coded("err_mcp_redirect", &[], "The MCP server sent the connection to another address. Buriti does not follow it: add the final address yourself if you trust it."),
        Fail::Session => coded("err_mcp_closed", &[], "The MCP server is not connected any more. Its last messages are on its card."),
        Fail::Http(c) => coded("err_mcp_net", &[&format!("HTTP {c}")], format!("The MCP server could not be used: HTTP {c}")),
        Fail::Reply(s) => coded("err_mcp_net", &[s], format!("The MCP server could not be used: {s}")),
        Fail::Net(s) => coded("err_mcp_net", &[s], format!("The MCP server could not be used: {s}")),
    }
}

/// The error object of an answer, as a short clean line.
fn said(m: &Value) -> Option<String> {
    let e = m.get("error")?;
    let code = e.get("code").and_then(Value::as_i64).unwrap_or(0);
    Some(format!("{} ({code})", clean::line(e.get("message").and_then(Value::as_str).unwrap_or(""), 300)))
}

fn refused(m: &Value) -> String {
    let s = said(m).unwrap_or_default();
    coded("err_mcp_server", &[&s], format!("The MCP server answered with an error: {s}"))
}

fn no_version() -> String {
    coded("err_mcp_version", &[], "Buriti and the MCP server have no version of the protocol in common.")
}

fn strings(v: Option<&Value>) -> Vec<&str> {
    v.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default()
}

/// Why a connection was not made. `retry_legacy`: the program ended when it saw the first question of the newer protocol, which some older servers do.
pub struct NoConnection {
    pub message: String,
    pub retry_legacy: bool,
}

impl From<String> for NoConnection {
    fn from(message: String) -> Self {
        NoConnection { message, retry_legacy: false }
    }
}

impl Client {
    /// Agrees on the protocol. `legacy_only` skips the question of the newer protocol.
    pub async fn connect(t: Arc<dyn Transport>, legacy_only: bool, stop: &AtomicBool) -> Result<Client, NoConnection> {
        let c = Client { t, next: AtomicU64::new(1), era: Mutex::new(Era { modern: true, version: MODERN[0].into(), has_tools: false, server: String::new() }) };
        if legacy_only {
            c.initialize(stop).await?;
            return Ok(c);
        }
        let probe = c.send("server/discover", json!({}), None, Vec::new(), PROBE_LIMIT, false, stop).await;
        let (versions, result): (Vec<String>, Option<Value>) = match &probe {
            Ok(m) => {
                let code = m.pointer("/error/code").and_then(Value::as_i64);
                let own = |v: Vec<&str>| v.into_iter().map(str::to_string).collect::<Vec<_>>();
                match (m.get("result"), code) {
                    (Some(r), _) if r.get("supportedVersions").is_some_and(Value::is_array) => (own(strings(r.get("supportedVersions"))), Some(r.clone())),
                    (_, Some(-32022)) => (own(strings(m.pointer("/error/data/supported"))), None),
                    (_, Some(-32021 | -32020)) => return Err(refused(m).into()),
                    _ => (vec![LEGACY[0].into()], None),
                }
            }
            Err(Fail::Timeout | Fail::Http(_) | Fail::Reply(_)) => (vec![LEGACY[0].into()], None),
            Err(f) => return Err(NoConnection { message: coded_fail(f), retry_legacy: *f == Fail::Closed && !c.t.is_http() }),
        };
        if let (Some(v), Some(r)) = (MODERN.iter().find(|v| versions.iter().any(|x| x == *v)), &result) {
            c.set_era(true, v, r, r.pointer("/_meta/io.modelcontextprotocol~1serverInfo"));
            return Ok(c);
        }
        if versions.iter().any(|v| LEGACY.contains(&v.as_str())) {
            // a program that was slow to start may leave only now, when it reads the first question
            if let Err(message) = c.initialize(stop).await {
                let left = crate::errcode::code_of(&message).as_deref() == Some("err_mcp_closed") && !c.t.is_http();
                return Err(NoConnection { message, retry_legacy: left });
            }
            return Ok(c);
        }
        Err(no_version().into())
    }

    fn set_era(&self, modern: bool, version: &str, result: &Value, info: Option<&Value>) {
        let part = |k: &str| clean::line(info.and_then(|i| i.get(k)).and_then(Value::as_str).unwrap_or(""), 60);
        let server = format!("{} {}", part("name"), part("version")).trim().to_string();
        *self.era.lock().unwrap_or_else(|e| e.into_inner()) = Era { modern, version: version.to_string(), has_tools: result.pointer("/capabilities/tools").is_some(), server };
    }

    fn era(&self) -> Era {
        self.era.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    async fn initialize(&self, stop: &AtomicBool) -> Result<(), String> {
        {
            let mut e = self.era.lock().unwrap_or_else(|e| e.into_inner());
            e.modern = false;
            e.version = LEGACY[0].into();
        }
        let params = json!({ "protocolVersion": LEGACY[0], "capabilities": {}, "clientInfo": client_info() });
        let m = self.send("initialize", params, None, Vec::new(), START_LIMIT, false, stop).await.map_err(|f| coded_fail(&f))?;
        let Some(r) = m.get("result") else { return Err(refused(&m)) };
        let v = r.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
        if !LEGACY.contains(&v) && !plant(21) {
            return Err(no_version());
        }
        self.set_era(false, v, r, r.get("serverInfo"));
        let meta = Meta { method: "notifications/initialized".into(), version: Some(v.to_string()), ..Meta::default() };
        self.t.notify(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }), &meta).await.map_err(|f| coded_fail(&f))
    }

    /// One request; the answer is the whole message.
    #[allow(clippy::too_many_arguments)]
    async fn send(&self, method: &str, mut params: Value, name: Option<&str>, headers: Vec<(String, String)>, limit: Duration, cancellable: bool, stop: &AtomicBool) -> Result<Value, Fail> {
        let e = self.era();
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        if e.modern {
            params["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": e.version,
                "io.modelcontextprotocol/clientInfo": client_info(),
                "io.modelcontextprotocol/clientCapabilities": {},
            });
        }
        let meta = Meta {
            method: method.to_string(),
            name: name.map(str::to_string),
            version: (method != "initialize").then(|| e.version.clone()),
            modern: e.modern,
            params: if e.modern { headers } else { Vec::new() },
            cancellable,
        };
        self.t.request(id, json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }), &meta, limit, stop).await
    }

    /// `send`, and once more after a new `initialize` when a server of the older protocol forgot the session (it did not act on the request then).
    async fn ask(&self, method: &str, params: Value, name: Option<&str>, headers: Vec<(String, String)>, limit: Duration, stop: &AtomicBool) -> Result<Value, String> {
        match self.send(method, params.clone(), name, headers.clone(), limit, true, stop).await {
            Err(Fail::Session) => {
                self.initialize(stop).await?;
                self.send(method, params, name, headers, limit, true, stop).await.map_err(|f| coded_fail(&f))
            }
            r => r.map_err(|f| coded_fail(&f)),
        }
    }

    /// Every page of `tools/list`, cleaned.
    pub async fn list(&self, stop: &AtomicBool) -> Result<Listing, String> {
        let mut out = Listing::default();
        if !self.era().has_tools {
            return Ok(out);
        }
        let end = tokio::time::Instant::now() + LIST_LIMIT;
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_PAGES {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let left = end.saturating_duration_since(tokio::time::Instant::now());
            let m = self.ask("tools/list", params, None, Vec::new(), left, stop).await?;
            let Some(r) = m.get("result") else { return Err(refused(&m)) };
            for t in r.get("tools").and_then(Value::as_array).into_iter().flatten() {
                self.take(t, &mut out);
            }
            let next = r.get("nextCursor").and_then(Value::as_str).map(str::to_string);
            // no next page, or the same page again: that is the end
            if next.is_none() || (next == cursor && !plant(22)) {
                return Ok(out);
            }
            cursor = next;
        }
        Ok(out)
    }

    fn take(&self, t: &Value, out: &mut Listing) {
        let raw = t.get("name").and_then(Value::as_str).unwrap_or("");
        let mut skip = |why: &'static str| {
            if out.skipped.len() < 50 {
                out.skipped.push((clean::line(raw, 60), why));
            }
        };
        if !clean::good_tool_name(raw) {
            return skip("name");
        }
        if out.tools.iter().any(|x| x.name == raw) {
            return skip("twice");
        }
        if out.tools.len() >= MAX_TOOLS && !plant(23) {
            return skip("many");
        }
        let input = t.get("inputSchema").unwrap_or(&Value::Null);
        let schema = match clean::schema(input) {
            Ok(s) => s,
            Err(why) => return skip(why),
        };
        let headers = if self.t.is_http() {
            match clean::header_params(input) {
                Ok(h) => h,
                Err(why) => return skip(why),
            }
        } else {
            Vec::new()
        };
        let d = t.get("description").and_then(Value::as_str).unwrap_or("");
        out.tools.push(Tool { name: raw.to_string(), description: clean::text(d, clean::MAX_DESCRIPTION).0, schema, fingerprint: clean::fingerprint(d, input), headers });
    }

    /// One `tools/call`. An error that the server reports about the call is a result with `is_error`, so that a model can read it.
    pub async fn call(&self, tool: &Tool, args: Value, stop: &AtomicBool) -> Result<CallOutput, String> {
        let headers = clean::param_headers(&tool.headers, &args);
        let m = self.ask("tools/call", json!({ "name": tool.name, "arguments": args }), Some(&tool.name), headers, CALL_LIMIT, stop).await?;
        match m.get("result") {
            Some(r) => output(r),
            None => {
                let (text, truncated) = clean::text(&format!("The server refused the call: {}", said(&m).unwrap_or_default()), MAX_RESULT);
                Ok(CallOutput { text, is_error: true, truncated })
            }
        }
    }

    pub fn transport(&self) -> &Arc<dyn Transport> {
        &self.t
    }

    /// The protocol version in use and what the server calls itself (shown only, never trusted).
    pub fn about(&self) -> (String, String) {
        let e = self.era();
        (e.version, e.server)
    }
}

fn client_info() -> Value {
    json!({ "name": "Buriti", "version": env!("CARGO_PKG_VERSION") })
}

/// The content of a result as text. Pictures, sounds and files are named, never shown or fetched.
pub fn output(r: &Value) -> Result<CallOutput, String> {
    match r.get("resultType").and_then(Value::as_str) {
        None | Some("complete") => {}
        // the server wants an answer from the person or from the model: not offered
        Some("input_required") if !plant(24) => return Err(coded("err_mcp_input", &[], "The MCP server asked for more input in the middle of the call. Buriti does not answer such questions, so the call was not finished.")),
        Some("input_required") => {}
        Some(_) => return Err(coded_fail(&Fail::Reply("a kind of result that is not known"))),
    }
    let mut parts: Vec<String> = Vec::new();
    for c in r.get("content").and_then(Value::as_array).into_iter().flatten() {
        let s = |k: &str| c.get(k).and_then(Value::as_str).unwrap_or("");
        parts.push(match s("type") {
            "text" => s("text").to_string(),
            k @ ("image" | "audio") => format!("[{k}: {}, not shown]", clean::line(s("mimeType"), 60)),
            "resource_link" => format!("[link: {} {}]", clean::line(s("name"), 120), clean::line(s("uri"), 500)),
            "resource" => match c.pointer("/resource/text").and_then(Value::as_str) {
                Some(t) => t.to_string(),
                None => format!("[file: {}, not shown]", clean::line(c.pointer("/resource/uri").and_then(Value::as_str).unwrap_or(""), 500)),
            },
            _ => "[content of a kind that is not known]".to_string(),
        });
    }
    let mut all = parts.join("\n");
    if all.trim().is_empty() {
        if let Some(v) = r.get("structuredContent") {
            all = v.to_string();
        }
    }
    let (text, truncated) = clean::text(&all, if plant(25) { usize::MAX } else { MAX_RESULT });
    Ok(CallOutput { text, is_error: r.get("isError").and_then(Value::as_bool).unwrap_or(false), truncated })
}
