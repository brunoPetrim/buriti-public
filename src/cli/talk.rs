//! Commands that talk to a model: run, chat, transcribe.

use std::io::Read;

use serde_json::{json, Value};

use super::{
    args::Args,
    common::{ensure_ready, select_model},
    ctx::{write_raw, CliError, CliResult, Ctx},
    lineedit::Hist,
    registry::Instance,
    sigint,
};

/// The parameters and the conversation of a chat.
#[derive(Debug, Clone, Default)]
pub struct ChatState {
    pub system: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub history: Vec<(String, String)>,
}

#[derive(Debug, PartialEq)]
pub enum ChatCmd {
    /// not a `/command`: send it to the model
    Text,
    Bye,
    /// handled; print this
    Said(String),
}

impl ChatState {
    pub fn from_args(a: &Args) -> Result<Self, CliError> {
        let mut s = ChatState::default();
        if let Some(t) = a.get("system") {
            s.system = Some(t.to_string());
        }
        if let Some(t) = a.num::<f64>("temperature")? {
            check_temperature(t)?;
            s.temperature = Some(t);
        }
        s.max_tokens = a.num::<u64>("max-tokens")?;
        Ok(s)
    }

    /// The JSON body of `POST /api/chat` for the conversation so far.
    pub fn body(&self) -> Value {
        let mut msgs: Vec<Value> = Vec::new();
        if let Some(s) = self.system.as_ref().filter(|s| !s.is_empty()) {
            msgs.push(json!({ "role": "system", "content": s }));
        }
        for (r, t) in &self.history {
            msgs.push(json!({ "role": r, "content": t }));
        }
        let mut b = json!({ "messages": msgs });
        if let Some(t) = self.temperature {
            b["temperature"] = json!(t);
        }
        if let Some(n) = self.max_tokens {
            b["max_tokens"] = json!(n);
        }
        b
    }

    pub fn show(&self) -> String {
        format!(
            "system: {}\ntemperature: {}\nmax_tokens: {}\nturns: {}",
            self.system.as_deref().unwrap_or("(none)"),
            self.temperature.map_or("(model default)".to_string(), |t| t.to_string()),
            self.max_tokens.map_or("(model default)".to_string(), |t| t.to_string()),
            self.history.len() / 2
        )
    }

    /// Interprets a line that starts with `/`: `/bye`, `/clear`, `/set`, `/show`, `/help`.
    pub fn command(&mut self, line: &str) -> ChatCmd {
        let t = line.trim();
        if !t.starts_with('/') {
            return ChatCmd::Text;
        }
        let (cmd, rest) = t.split_once(char::is_whitespace).map(|(c, r)| (c, r.trim())).unwrap_or((t, ""));
        match cmd {
            "/bye" | "/exit" | "/quit" => ChatCmd::Bye,
            "/clear" => {
                self.history.clear();
                ChatCmd::Said("Conversation cleared.".into())
            }
            "/show" => ChatCmd::Said(self.show()),
            "/help" | "/?" => ChatCmd::Said("/bye  leave\n/clear  forget the conversation\n/set system <text>\n/set temperature <0 to 2>\n/set max_tokens <n>\n/show  current parameters".into()),
            "/set" => {
                let (key, val) = rest.split_once(char::is_whitespace).map(|(k, v)| (k, v.trim())).unwrap_or((rest, ""));
                match key {
                    "system" => {
                        self.system = (!val.is_empty()).then(|| val.to_string());
                        ChatCmd::Said("system message set.".into())
                    }
                    "temperature" => match val.parse::<f64>() {
                        Ok(t) if check_temperature(t).is_ok() => {
                            self.temperature = Some(t);
                            ChatCmd::Said(format!("temperature = {t}"))
                        }
                        _ => ChatCmd::Said("temperature must be a number from 0 to 2".into()),
                    },
                    "max_tokens" | "max-tokens" => match val.parse::<u64>() {
                        Ok(n) if n > 0 => {
                            self.max_tokens = Some(n);
                            ChatCmd::Said(format!("max_tokens = {n}"))
                        }
                        _ => ChatCmd::Said("max_tokens must be a positive whole number".into()),
                    },
                    _ => ChatCmd::Said("usage: /set system|temperature|max_tokens <value>".into()),
                }
            }
            other => ChatCmd::Said(format!("unknown command {other}; type /help")),
        }
    }
}

fn check_temperature(t: f64) -> Result<(), CliError> {
    if (0.0..=2.0).contains(&t) {
        Ok(())
    } else {
        Err(CliError::usage("--temperature must be a number from 0 to 2"))
    }
}

async fn read_piped_stdin() -> String {
    tokio::task::spawn_blocking(|| {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        s
    })
    .await
    .unwrap_or_default()
}

pub async fn run(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti run <model> [prompt...]";
    a.needs(1, "the model", U)?;
    let mut st = ChatState::from_args(&a)?;
    let c = ctx.client(Instance::Boot).await?;
    let model = select_model(&c, &a.pos[0]).await?;
    ensure_ready(&c, ctx).await?;
    let mut prompt = a.rest_from(1);
    if prompt.trim().is_empty() {
        if ctx.tty || ctx.in_prompt {
            return chat_loop(ctx, &c, st, &model).await;
        }
        // stdin is read ONLY when there is no prompt on the command line: a script that gives one must never wait for input
        prompt = read_piped_stdin().await;
        if prompt.trim().is_empty() {
            return Err(CliError::usage("no prompt: give it after the model name, or pipe it in"));
        }
    }
    st.history.push(("user".into(), prompt));
    let json = ctx.json;
    let out = {
        let out = ctx.out.clone();
        c.stream_chat(&st.body(), |t| {
            if !json {
                write_raw(&out, t);
            }
        })
        .await?
    };
    if json {
        ctx.say_json(&json!({ "model": model, "text": out.text, "usage": out.usage }));
    } else if !out.text.ends_with('\n') {
        ctx.raw("\n");
    }
    Ok(())
}

pub async fn chat(ctx: &mut Ctx, a: Args) -> CliResult {
    a.max(1, "buriti chat [<model>]")?;
    let st = ChatState::from_args(&a)?;
    let c = ctx.client(Instance::Boot).await?;
    let model = if let Some(m) = a.pos.first() {
        select_model(&c, m).await?
    } else {
        let s = c.get("/api/settings").await?;
        let m = if s["model_path"].as_str().is_some_and(|p| !p.is_empty()) { s["model_path"].as_str().unwrap_or("").to_string() } else { s["model"].as_str().unwrap_or("").to_string() };
        if m.is_empty() {
            return Err(CliError::usage("no model is selected: `buriti chat <model>` (see `buriti list`)"));
        }
        m
    };
    ensure_ready(&c, ctx).await?;
    chat_loop(ctx, &c, st, &model).await
}

async fn chat_loop(ctx: &mut Ctx, c: &super::client::Client, mut st: ChatState, model: &str) -> CliResult {
    let interactive = ctx.tty && !ctx.json;
    if interactive {
        ctx.say(&format!("Chat with {model}. /bye leaves, /help lists the commands."));
    }
    loop {
        let Some(line) = ctx.ask(if interactive { ">>> " } else { "" }, Hist::Session).await else { break };
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        match st.command(&line) {
            ChatCmd::Bye => break,
            ChatCmd::Said(t) => {
                ctx.say(&t);
                continue;
            }
            ChatCmd::Text => {}
        }
        st.history.push(("user".into(), line));
        let json = ctx.json;
        let res = {
            let out = ctx.out.clone();
            // Ctrl+C stops the answer (not the program) while it is generated; with no guard (not a terminal, or the platform
            // refuses) the system acts as before
            let guard = if interactive { sigint::Guard::install() } else { None };
            let r = c
                .stream_chat_cancellable(
                    &st.body(),
                    |t| {
                        if !json {
                            write_raw(&out, t);
                        }
                    },
                    || guard.is_some() && sigint::requested(),
                )
                .await;
            drop(guard);
            r
        };
        match res {
            Ok(o) if o.cancelled => {
                ctx.say("\n(answer stopped)");
                if o.text.is_empty() {
                    st.history.pop(); // nothing arrived: the question is not part of the conversation
                } else {
                    st.history.push(("assistant".into(), o.text)); // what arrived stays in the conversation
                }
            }
            Ok(o) => {
                if json {
                    ctx.say_json(&json!({ "role": "assistant", "text": o.text }));
                } else {
                    ctx.raw("\n");
                }
                st.history.push(("assistant".into(), o.text));
            }
            Err(e) => {
                st.history.pop(); // the question that failed is not part of the conversation
                if json {
                    ctx.say_json(&e.to_json());
                } else {
                    ctx.say(&format!("\nerror: {}", e.msg));
                }
            }
        }
    }
    Ok(())
}

/// The body of a `multipart/form-data` request with one file and some text fields.
pub fn multipart_body(boundary: &str, file_name: &str, file: &[u8], fields: &[(&str, &str)]) -> Vec<u8> {
    let clean: String = file_name.chars().filter(|c| !c.is_control() && *c != '"' && *c != '\\').collect();
    let mut b: Vec<u8> = Vec::new();
    for (k, v) in fields {
        b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{clean}\"\r\nContent-Type: application/octet-stream\r\n\r\n").as_bytes());
    b.extend_from_slice(file);
    b.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    b
}

pub async fn transcribe(ctx: &mut Ctx, a: Args) -> CliResult {
    const U: &str = "buriti transcribe <file> [--language <xx>] [--format text|json|srt|vtt]";
    a.needs(1, "the audio file", U)?;
    a.max(1, U)?;
    let fmt = if ctx.json { "json" } else { a.get("format").unwrap_or("text") };
    if !["text", "json", "srt", "vtt"].contains(&fmt) {
        return Err(CliError::usage("--format must be text, json, srt or vtt"));
    }
    let lang = a.get("language").unwrap_or("");
    if !lang.is_empty() && !(lang.len() == 2 && lang.bytes().all(|b| b.is_ascii_alphabetic())) {
        return Err(CliError::usage("--language must be a two-letter code such as en or pt"));
    }
    let path = std::path::Path::new(&a.pos[0]);
    let bytes = std::fs::read(path).map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { CliError::not_found(format!("no such file: {}", a.pos[0])) } else { CliError::fail(format!("could not read {}: {e}", a.pos[0])) })?;
    if bytes.len() > crate::transcribe::MAX_BODY - 4096 {
        return Err(CliError::fail("the audio file is larger than 25 MB (the limit of the transcription route)"));
    }
    let c = ctx.client(Instance::Boot).await?;
    let s = c.get("/api/settings").await?;
    let model = if s["model_path"].as_str().is_some_and(|p| !p.is_empty()) {
        std::path::Path::new(s["model_path"].as_str().unwrap_or("")).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
    } else {
        s["model"].as_str().unwrap_or("").to_string()
    };
    if !model.is_empty() {
        ensure_ready(&c, ctx).await?;
    }
    let key = c.get("/api/apikey").await?["key"].as_str().unwrap_or("").to_string();
    let mut raw = [0u8; 8];
    let _ = getrandom::fill(&mut raw);
    let boundary = format!("buriti-{}", raw.iter().map(|b| format!("{b:02x}")).collect::<String>());
    let fname = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "audio".into());
    let mut fields: Vec<(&str, &str)> = vec![("model", if model.is_empty() { "buriti" } else { model.as_str() }), ("response_format", fmt)];
    if !lang.is_empty() {
        fields.push(("language", lang));
    }
    let body = multipart_body(&boundary, &fname, &bytes, &fields);
    let text = c.transcribe(&key, &format!("multipart/form-data; boundary={boundary}"), body).await?;
    if fmt == "text" || fmt == "srt" || fmt == "vtt" {
        ctx.raw(&text);
        if !text.ends_with('\n') {
            ctx.raw("\n");
        }
    } else {
        ctx.say(text.trim());
    }
    Ok(())
}
