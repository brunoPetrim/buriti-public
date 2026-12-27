//! MCP client (ROADMAP 86): Buriti connects to MCP servers and uses their tools. Protocol: the specification of modelcontextprotocol.io, revision
//! 2026-07-28 (current on 2026-12-26), and the older revisions with a handshake (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05) for the servers that do
//! not speak it yet. Only tools: no resources, prompts, sampling, elicitation or roots, and no OAuth.
//!
//! What protects the owner:
//! - OFF by default, and only the person at this computer can use it (`api.rs`, `lan::ROUTE_CLASSES`): never a device of the network, never the `/v1` key.
//! - Adding a server starts nothing. A program is started only by a press, after a consent that covers the program path, its arguments, the names of its
//!   variables and the SHA-256 of the program file (`store.rs`); any change asks again. Nothing starts with Buriti and nothing is started again by itself.
//! - No shell, an absolute path, a scrubbed environment, an empty folder of its own, and the whole tree of processes ends with a press or with Buriti
//!   (`wire.rs`, `child_guard.rs`).
//! - https, or http to this computer; no redirect to another origin (`http.rs`). Tokens are encrypted on disk and never shown again.
//! - Everything a server says is data: cleaned and cut (`clean.rs`). A new tool is Off. A permitted tool whose description or schema changed goes back to Ask.
//!
//! What this does NOT do: a program that the owner starts has all the rights of the owner (there is no sandbox), and the files its arguments name (a script)
//! are not checked. The confirmation says both.
//!
//! Planted defects (`BURITI_PLANT_A64_MCP=<n>`, test builds only): the list is at the top of `tests.rs`.

pub mod api;
mod clean;
mod client;
mod http;
mod store;
#[cfg(test)]
mod tests;
mod wire;

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

use chacha20poly1305::ChaCha20Poly1305;
use serde_json::{json, Value};

use crate::{errcode::coded, server::Shared};
use client::{Client, Tool};
use store::{Grant, Kind, Server, Store};
use wire::Transport;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static CURRENT: OnceLock<u32> = OnceLock::new();
    *CURRENT.get_or_init(|| std::env::var("BURITI_PLANT_A64_MCP").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the contract with the agent loop

#[derive(Clone, Debug, serde::Serialize)]
pub struct ToolInfo {
    /// id of the server in our list ([a-z0-9-], at most 40)
    pub server: String,
    /// the name the owner typed
    pub server_name: String,
    /// the tool's own name
    pub name: String,
    /// cut to 1000 characters, control characters removed: DATA written by a third party
    pub description: String,
    /// the input JSON Schema
    pub schema: Value,
    pub permission: Permission,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Permission {
    /// a new tool is Off
    Off,
    Ask,
    Always,
}

#[derive(Clone, Debug)]
pub struct CallOutput {
    pub text: String,
    pub is_error: bool,
    pub truncated: bool,
}

/// Tools of the servers that are ON and connected, with permission Ask or Always.
pub async fn enabled_tools(st: &Shared) -> Vec<ToolInfo> {
    let hub = hub(st);
    let mut out = Vec::new();
    for live in hub.connected() {
        // a server that cannot be asked now offers nothing
        if hub.refresh(&live, false, &AtomicBool::new(false)).await.is_err() {
            continue;
        }
        out.extend(hub.infos(&live).into_iter().filter(|t| t.permission != Permission::Off));
    }
    out
}

/// One call. `approved` = the person pressed Allow for THIS call. With permission Ask and `approved == false`, or with Off, it returns a coded error and
/// calls nothing.
pub async fn call(st: &Shared, server: &str, tool: &str, args: Value, approved: bool, stop: Arc<AtomicBool>) -> Result<CallOutput, String> {
    hub(st).call(server, tool, args, approved, &stop).await
}

/// Ends every program and connection (Buriti is closing).
pub async fn shutdown(st: &Shared) {
    hub(st).stop_all().await;
}

// ------------------------------------------------------------------------------------------------ the state

/// A tool list older than this is asked again before it is used.
const FRESH: Duration = Duration::from_secs(300);
const MAX_ARGS_BYTES: usize = 256 * 1024;

/// A connected server.
struct Live {
    id: String,
    client: Client,
    secrets: Vec<String>,
    tools: Mutex<(Vec<Tool>, Vec<(String, &'static str)>)>,
    listed: Mutex<Instant>,
    /// one refresh at a time
    refreshing: tokio::sync::Mutex<()>,
}

impl Live {
    fn t(&self) -> &Arc<dyn Transport> {
        self.client.transport()
    }
    fn tool(&self, name: &str) -> Option<Tool> {
        lock(&self.tools).0.iter().find(|t| t.name == name).cloned()
    }
    fn hide(&self, s: &str) -> String {
        store::redact(s, &self.secrets)
    }
}

struct Inner {
    /// the list, or why it could not be read (then nothing is ever written over it)
    store: Result<Store, String>,
    live: HashMap<String, Arc<Live>>,
    /// servers that are starting, with the flag that stops them
    starting: HashMap<String, Arc<AtomicBool>>,
}

pub(crate) struct Hub {
    home: PathBuf,
    cipher: ChaCha20Poly1305,
    inner: Mutex<Inner>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The state of this data folder. It is made on first use: a Buriti that never uses MCP reads and writes nothing.
fn hub(st: &Shared) -> Arc<Hub> {
    static HUBS: Mutex<Vec<Arc<Hub>>> = Mutex::new(Vec::new());
    let mut v = lock(&HUBS);
    if let Some(h) = v.iter().rev().find(|h| h.home == st.paths.home) {
        return h.clone();
    }
    let h = Arc::new(Hub::open(st.paths.home.clone(), st.history.cipher()));
    v.push(h.clone());
    h
}

fn err_unknown() -> String {
    coded("err_mcp_unknown", &[], "There is no MCP server with this name in the list.")
}

fn err_off() -> String {
    coded("err_mcp_off", &[], "MCP servers are switched off in Settings.")
}

fn err_not_connected() -> String {
    client::coded_fail(&wire::Fail::Closed)
}

fn err_tool_changed(tool: &str) -> String {
    coded("err_mcp_changed", &[tool], format!("The server changed the description or the parameters of the tool {tool}. Look at it again in Settings before it is used."))
}

/// Frees the "starting" mark whatever happens to the start.
struct Starting<'a>(&'a Hub, String);

impl Drop for Starting<'_> {
    fn drop(&mut self) {
        lock(&self.0.inner).starting.remove(&self.1);
    }
}

impl Hub {
    fn open(home: PathBuf, cipher: ChaCha20Poly1305) -> Hub {
        let store = store::load(&store::path(&home), &cipher);
        Hub { home, cipher, inner: Mutex::new(Inner { store, live: HashMap::new(), starting: HashMap::new() }) }
    }

    /// Changes the list and saves it; when the file cannot be written nothing changes.
    fn change<R>(&self, g: &mut Inner, f: impl FnOnce(&mut Store) -> Result<R, String>) -> Result<R, String> {
        let mut s = g.store.clone()?;
        let r = f(&mut s)?;
        store::save(&store::path(&self.home), &self.cipher, &s)?;
        g.store = Ok(s);
        Ok(r)
    }

    fn server(&self, id: &str) -> Result<Server, String> {
        let g = lock(&self.inner);
        let s = g.store.as_ref().map_err(|e| e.clone())?;
        s.servers.iter().find(|x| x.id == id).cloned().ok_or_else(err_unknown)
    }

    fn is_on(&self) -> bool {
        lock(&self.inner).store.as_ref().is_ok_and(|s| s.enabled)
    }

    /// The connected servers in the order of the list; none when the switch is off.
    fn connected(&self) -> Vec<Arc<Live>> {
        let g = lock(&self.inner);
        let Ok(s) = &g.store else { return Vec::new() };
        if !s.enabled && !plant(26) {
            return Vec::new();
        }
        s.servers.iter().filter_map(|x| g.live.get(&x.id)).filter(|l| l.t().is_open()).cloned().collect()
    }

    // -------------------------------------------------------------------------------------------- the list

    pub(crate) async fn set_enabled(&self, on: bool) -> Result<(), String> {
        self.change(&mut lock(&self.inner), |s| {
            s.enabled = on;
            Ok(())
        })?;
        if !on {
            self.stop_all().await;
        }
        Ok(())
    }

    /// Adds a server to the list. Nothing is started and nothing is contacted.
    pub(crate) fn add(&self, n: &store::NewServer) -> Result<String, String> {
        self.change(&mut lock(&self.inner), |s| {
            let x = store::make(n, &s.servers)?;
            let id = x.id.clone();
            s.servers.push(x);
            Ok(id)
        })
    }

    pub(crate) async fn remove(&self, id: &str) -> Result<(), String> {
        self.server(id)?;
        self.stop(id).await;
        self.change(&mut lock(&self.inner), |s| {
            s.servers.retain(|x| x.id != id);
            Ok(())
        })?;
        let _ = std::fs::remove_dir(self.work_dir(id)); // only when the program left nothing in it
        Ok(())
    }

    fn work_dir(&self, id: &str) -> PathBuf {
        self.home.join("mcp-work").join(id)
    }

    // -------------------------------------------------------------------------------------------- start and stop

    /// What a start would run (programs only), and whether the owner already agreed to exactly that.
    pub(crate) async fn confirm(&self, id: &str) -> Result<Option<(store::Confirm, bool)>, String> {
        let s = self.server(id)?;
        let Kind::Stdio { program, args, env } = s.kind else { return Ok(None) };
        let (c, _) = tokio::task::spawn_blocking(move || store::confirm(&program, &args, &env)).await.map_err(|_| "internal failure".to_string())??;
        let agreed = s.consent.as_deref() == Some(c.hash.as_str());
        Ok(Some((c, agreed)))
    }

    /// Connects one server. `consent` = the hash of the confirmation that the owner accepted now, if any.
    pub(crate) async fn start(&self, id: &str, consent: Option<&str>) -> Result<(), String> {
        let stop = Arc::new(AtomicBool::new(false));
        let (def, old) = {
            let mut g = lock(&self.inner);
            let s = g.store.as_ref().map_err(|e| e.clone())?;
            if !s.enabled && !plant(26) {
                return Err(err_off());
            }
            let def = s.servers.iter().find(|x| x.id == id).cloned().ok_or_else(err_unknown)?;
            if g.starting.contains_key(id) || g.live.get(id).is_some_and(|l| l.t().is_open()) {
                return Err(coded("err_mcp_running", &[], "This MCP server is already connected or is starting."));
            }
            g.starting.insert(id.to_string(), stop.clone());
            (def, g.live.remove(id))
        };
        let _mark = Starting(self, id.to_string());
        if let Some(o) = old {
            o.t().close().await; // what is left of a program that ended by itself
        }
        let client = self.open_client(&def, consent, &stop).await?;
        self.enter(def, client, &stop).await
    }

    /// Lists the tools of a new connection and puts it among the connected servers.
    async fn enter(&self, def: Server, client: Client, stop: &Arc<AtomicBool>) -> Result<(), String> {
        let secrets = def.secrets();
        let live = Arc::new(Live {
            id: def.id.clone(),
            client,
            tools: Mutex::new((Vec::new(), Vec::new())),
            listed: Mutex::new(Instant::now()),
            refreshing: tokio::sync::Mutex::new(()),
            secrets,
        });
        if let Err(e) = self.refresh(&live, true, stop).await {
            live.t().close().await;
            return Err(live.hide(&e));
        }
        let kept = {
            let mut g = lock(&self.inner);
            // the owner may have pressed Stop, switched MCP off or removed the server meanwhile
            let ok = !stop.load(Ordering::SeqCst) && g.store.as_ref().is_ok_and(|s| (s.enabled || plant(26)) && s.servers.iter().any(|x| x.id == def.id));
            if ok {
                g.live.insert(def.id.clone(), live.clone());
            }
            ok
        };
        if !kept {
            live.t().close().await;
            return Err(client::coded_fail(&wire::Fail::Stopped));
        }
        crate::devpanel::log(format!("mcp: server {} connected", def.id));
        Ok(())
    }

    async fn open_client(&self, def: &Server, consent: Option<&str>, stop: &AtomicBool) -> Result<Client, String> {
        let (program, args, env) = match &def.kind {
            Kind::Http { url, headers } => {
                let t: Arc<dyn Transport> = Arc::new(http::HttpTransport::new(url, headers)?);
                return Client::connect(t, false, stop).await.map_err(|e| e.message);
            }
            Kind::Stdio { program, args, env } => (program.clone(), args.clone(), env.clone()),
        };
        // the program file stays locked (Windows) from here until it runs, so what was checked is what starts
        let (p2, a2, e2) = (program.clone(), args.clone(), env.clone());
        let (c, _pinned) = tokio::task::spawn_blocking(move || store::confirm(&p2, &a2, &e2)).await.map_err(|_| "internal failure".to_string())??;
        if !plant(27) {
            if def.consent.as_deref() != Some(c.hash.as_str()) {
                if consent != Some(c.hash.as_str()) {
                    return Err(coded("err_mcp_consent", &[], "This program needs your confirmation before it starts: it is new, or the program, its arguments or its variables changed."));
                }
                self.change(&mut lock(&self.inner), |s| {
                    if let Some(x) = s.servers.iter_mut().find(|x| x.id == def.id) {
                        x.consent = Some(c.hash.clone());
                    }
                    Ok(())
                })?;
            }
        }
        // Some servers of the older protocol leave when they see the first question of the newer one. That is still the same press: the same
        // confirmed program is opened once more and asked the old way. A server that ends later is never opened again without a press.
        let secrets = def.secrets();
        for legacy_only in [false, true] {
            let t = Arc::new(wire::spawn(&program, &args, &env, &self.work_dir(&def.id))?);
            let t2: Arc<dyn Transport> = t.clone();
            match Client::connect(t2, legacy_only, stop).await {
                Ok(cl) => return Ok(cl),
                Err(e) => {
                    t.close().await;
                    if e.retry_legacy && !legacy_only {
                        continue;
                    }
                    let tail = store::redact(&t.tail(), &secrets);
                    let last = clean::line(tail.trim().lines().last().unwrap_or(""), 300);
                    return Err(if last.is_empty() { e.message } else { coded("err_mcp_start_tail", &[&e.message, &last], format!("{} The program said: {last}", crate::errcode::english(&e.message))) });
                }
            }
        }
        Err(err_not_connected())
    }

    /// Ends one server: its program and everything it started, or its connection.
    pub(crate) async fn stop(&self, id: &str) {
        let live = {
            let mut g = lock(&self.inner);
            if let Some(f) = g.starting.get(id) {
                f.store(true, Ordering::SeqCst);
            }
            g.live.remove(id)
        };
        if let Some(l) = live {
            l.t().close().await;
            crate::devpanel::log(format!("mcp: server {id} stopped"));
        }
    }

    pub(crate) async fn stop_all(&self) {
        let all: Vec<Arc<Live>> = {
            let mut g = lock(&self.inner);
            for f in g.starting.values() {
                f.store(true, Ordering::SeqCst);
            }
            g.live.drain().map(|(_, l)| l).collect()
        };
        let mut set = tokio::task::JoinSet::new();
        for l in all {
            set.spawn(async move { l.t().close().await });
        }
        while set.join_next().await.is_some() {}
    }

    // -------------------------------------------------------------------------------------------- tools and permissions

    /// Asks for the tools again when `force`, when the server said that they changed, or when the list is old. Gives back the names of the permitted tools
    /// that are not what the owner permitted any more: they are at Ask from now on.
    async fn refresh(&self, live: &Live, force: bool, stop: &AtomicBool) -> Result<Vec<String>, String> {
        let _one = live.refreshing.lock().await;
        let told = live.t().take_changed();
        if !force && !told && lock(&live.listed).elapsed() < FRESH {
            return Ok(Vec::new());
        }
        let l = match live.client.list(stop).await {
            Ok(l) => l,
            Err(e) => {
                // the next use has to ask again
                if let Some(t) = Instant::now().checked_sub(FRESH) {
                    *lock(&live.listed) = t;
                }
                return Err(live.hide(&e));
            }
        };
        let mut g = lock(&self.inner);
        let before = g.store.as_ref().map_err(|e| e.clone())?.servers.iter().find(|x| x.id == live.id).cloned().ok_or_else(err_unknown)?;
        let mut grants = before.tools.clone();
        let mut changed = Vec::new();
        for t in &l.tools {
            let Some(x) = grants.get_mut(&t.name) else { continue };
            if x.fingerprint == t.fingerprint || plant(28) {
                continue;
            }
            x.fingerprint = t.fingerprint.clone();
            if x.permission != Permission::Off {
                x.permission = Permission::Ask;
                x.changed = true;
                changed.push(t.name.clone());
            }
        }
        if grants != before.tools {
            self.change(&mut g, |s| {
                if let Some(x) = s.servers.iter_mut().find(|x| x.id == live.id) {
                    x.tools = grants;
                }
                Ok(())
            })?;
        }
        *lock(&live.tools) = (l.tools, l.skipped);
        *lock(&live.listed) = Instant::now();
        Ok(changed)
    }

    fn grants(&self, id: &str) -> std::collections::BTreeMap<String, Grant> {
        self.server(id).map(|s| s.tools).unwrap_or_default()
    }

    /// Every tool of a connected server with its permission; a tool the owner never decided about is Off.
    fn infos(&self, live: &Live) -> Vec<ToolInfo> {
        let Ok(def) = self.server(&live.id) else { return Vec::new() };
        lock(&live.tools)
            .0
            .iter()
            .map(|t| ToolInfo {
                server: live.id.clone(),
                server_name: def.name.clone(),
                name: t.name.clone(),
                description: live.hide(&t.description),
                schema: t.schema.clone(),
                permission: allowed(def.tools.get(&t.name), &t.fingerprint),
            })
            .collect()
    }

    fn live(&self, id: &str) -> Result<Arc<Live>, String> {
        self.server(id)?;
        self.connected().into_iter().find(|l| l.id == id).ok_or_else(err_not_connected)
    }

    /// Decides about one tool. `fingerprint` = what the page showed: when the tool changed since then, nothing is decided.
    pub(crate) fn permit(&self, id: &str, tool: &str, permission: Permission, fingerprint: &str) -> Result<(), String> {
        let live = self.live(id)?;
        let t = live.tool(tool).ok_or_else(|| err_no_tool(tool))?;
        if t.fingerprint != fingerprint && !plant(29) {
            return Err(err_tool_changed(tool));
        }
        self.change(&mut lock(&self.inner), |s| {
            let x = s.servers.iter_mut().find(|x| x.id == id).ok_or_else(err_unknown)?;
            x.tools.insert(tool.to_string(), Grant { permission, fingerprint: t.fingerprint.clone(), changed: false });
            Ok(())
        })
    }

    pub(crate) async fn call(&self, id: &str, tool: &str, args: Value, approved: bool, stop: &AtomicBool) -> Result<CallOutput, String> {
        if !self.is_on() && !plant(26) {
            return Err(err_off());
        }
        let live = self.live(id)?;
        // a change noticed now came after the approval, so the approval is not for this tool any more
        if self.refresh(&live, false, stop).await?.iter().any(|n| n == tool) {
            return Err(err_tool_changed(tool));
        }
        let t = live.tool(tool).ok_or_else(|| err_no_tool(tool))?;
        match allowed(self.grants(id).get(tool), &t.fingerprint) {
            Permission::Always => {}
            Permission::Ask if approved || plant(30) => {}
            Permission::Ask => return Err(coded("err_mcp_ask", &[tool], format!("The tool {tool} needs your permission for each call."))),
            Permission::Off if plant(31) => {}
            Permission::Off => return Err(coded("err_mcp_tool_off", &[tool], format!("The tool {tool} is off. Allow it in Settings first."))),
        }
        let args = if args.is_null() { json!({}) } else { args };
        if !args.is_object() || args.to_string().len() > MAX_ARGS_BYTES {
            return Err(coded("err_mcp_args", &[], "The arguments of a tool must be a JSON object of at most 256 KB."));
        }
        if stop.load(Ordering::SeqCst) {
            return Err(client::coded_fail(&wire::Fail::Stopped));
        }
        let r = live.client.call(&t, args, stop).await;
        crate::devpanel::log(format!("mcp: {id} {tool} {}", if r.is_ok() { "answered" } else { "failed" }));
        match r {
            Ok(mut o) => {
                o.text = live.hide(&o.text);
                Ok(o)
            }
            Err(e) => Err(live.hide(&e)),
        }
    }

    // -------------------------------------------------------------------------------------------- what the page sees

    /// The list for the page: names of variables and headers, never a value.
    pub(crate) fn view(&self) -> Value {
        let (store, live, starting) = {
            let g = lock(&self.inner);
            (g.store.clone(), g.live.clone(), g.starting.keys().cloned().collect::<Vec<_>>())
        };
        let store = match store {
            Ok(s) => s,
            Err(e) => return json!({ "enabled": false, "servers": [], "error": e, "protocol": client::MODERN[0] }),
        };
        let servers: Vec<Value> = store.servers.iter().map(|s| self.server_view(s, live.get(&s.id), starting.contains(&s.id))).collect();
        json!({ "enabled": store.enabled, "servers": servers, "error": null, "protocol": client::MODERN[0], "max_servers": store::MAX_SERVERS })
    }

    fn server_view(&self, s: &Server, live: Option<&Arc<Live>>, starting: bool) -> Value {
        let mut v = match &s.kind {
            Kind::Stdio { program, args, env } => json!({
                "kind": "stdio", "program": program, "args": args, "env_names": env.keys().collect::<Vec<_>>(), "runner": store::runner_of(program, args),
            }),
            Kind::Http { url, headers } => json!({ "kind": "http", "url": shown_url(url), "header_names": headers.keys().collect::<Vec<_>>() }),
        };
        if plant(32) {
            v["raw"] = serde_json::to_value(s).unwrap_or(Value::Null); // planted: the values go out too
        }
        v["id"] = json!(s.id);
        v["name"] = json!(s.name);
        v["state"] = json!(match live {
            _ if starting => "starting",
            Some(l) if l.t().is_open() => "on",
            Some(_) => "ended",
            None => "off",
        });
        let Some(l) = live else { return v };
        let (version, about) = l.client.about();
        v["version"] = json!(version);
        v["about"] = json!(l.hide(&about));
        v["tail"] = json!(l.hide(&l.t().tail()));
        let t = lock(&l.tools);
        v["tools"] = t
            .0
            .iter()
            .map(|x| {
                let g = s.tools.get(&x.name);
                json!({
                    "name": x.name, "description": l.hide(&x.description), "schema": x.schema, "fingerprint": x.fingerprint,
                    "permission": allowed(g, &x.fingerprint), "changed": g.is_some_and(|g| g.changed),
                })
            })
            .collect::<Vec<Value>>()
            .into();
        v["skipped"] = t.1.iter().map(|(n, why)| json!({ "name": n, "why": why })).collect::<Vec<Value>>().into();
        v
    }
}

/// The permission that counts: Off without a decision; never Always for a tool that is not the one the owner decided about.
fn allowed(g: Option<&Grant>, fingerprint: &str) -> Permission {
    match g {
        None if plant(33) => Permission::Ask,
        None => Permission::Off,
        Some(g) if g.permission == Permission::Always && g.fingerprint != fingerprint && !plant(28) => Permission::Ask,
        Some(g) => g.permission,
    }
}

fn err_no_tool(tool: &str) -> String {
    let t = clean::line(tool, 60);
    coded("err_mcp_no_tool", &[&t], format!("The MCP server has no tool named {t}."))
}

/// An address without what comes after `?` (it often holds a key).
fn shown_url(u: &str) -> String {
    match u.split_once('?') {
        Some((a, _)) if !plant(32) => format!("{a}?..."),
        _ => u.to_string(),
    }
}
