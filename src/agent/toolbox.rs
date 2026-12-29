//! The real tools of the agent (A64). Each one is offered only when the owner ticked it for this run; nothing here reaches the internet or starts a shell.
//!
//! `search_documents` (an index of the document search), `ask_spreadsheet` (the question flow of `crate::sheets`), `run_program` (the restricted
//! language of `crate::interp`, in its child process), `list_files` and `read_file` (one folder, `files.rs`), `write_file` (a new file in that folder; asks
//! every time) and the tools of external servers (`crate::mcp`), which ask unless the owner set them to "always".

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

use async_trait::async_trait;
use serde_json::{json, Value};

use super::{cut_chars, files::Folder, plant, Model, ToolDef, Toolbox};
use crate::{
    engine::ChatMsg,
    errcode::coded,
    grammar::Grammar,
    interp::{self, RunOutput},
    mcp,
    server::Shared,
    sheets::{self, Table},
};

/// Runs a checked program over the table (the server: a child process).
pub type RunProgram = fn(&str, Option<&Table>) -> Result<RunOutput, String>;

pub fn run_in_child(code: &str, table: Option<&Table>) -> Result<RunOutput, String> {
    interp::child::run_isolated(code, table, &interp::Limits::default())
}

const LANGUAGE: &str = r#"Runs a short program and returns what it prints. A small language, not Python: `let x = 1;` declares and `x = x + 1;` changes; every statement ends with `;`; blocks need braces: `if a > 1 { } else { }`, `while a < 9 { }`, `for i in range(5) { }`. No imports, no methods, no +=. Functions: print(a, b) str(x) int(x) float(x) round(x, 2) abs(x) len(l) sum(l) mean(l) min(l) max(l) sort(l) distinct(l) join(l, ", ") split(s, ",") contains(s, "x") slice(s, 0, 4). append(l, x); adds x to the list variable l. Show every result with print."#;
const LANGUAGE_TABLE: &str = r#" The spreadsheet: rows() is the list of its rows, r["Name"] a cell of the row r, col("Name") a column, nrows() the number of rows, filter(rows(), "Name", "==", 1), group_by(rows(), "Name") gives a list of {key, rows, count}, pluck(l, "Name"). An empty cell is null."#;

#[cfg(test)]
pub(super) const LANGUAGE_ALL: (&str, &str) = (LANGUAGE, LANGUAGE_TABLE);

/// An external tool under the name that the model uses.
#[derive(Clone)]
pub struct External {
    pub alias: String,
    pub info: mcp::ToolInfo,
    /// The server changed the tool during this run: the person would be asked about words that are no longer true, so it is not called again.
    pub changed: Arc<AtomicBool>,
}

/// Names for external tools: letters, digits, `_` and `-` only, never equal to a tool of Buriti or to each other.
pub fn aliases(tools: Vec<mcp::ToolInfo>) -> Vec<External> {
    let mut out: Vec<External> = Vec::new();
    for info in tools {
        let clean = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect::<String>();
        let base: String = format!("x_{}_{}", clean(&info.server), clean(&info.name)).chars().take(56).collect();
        let mut alias = base.clone();
        let mut k = 2;
        while out.iter().any(|e| e.alias == alias) {
            alias = format!("{base}_{k}");
            k += 1;
        }
        out.push(External { alias, info, changed: Arc::default() });
    }
    out
}

/// What the owner ticked.
pub struct Real {
    /// `None` only in the tests of the tools that need no server
    pub st: Option<Shared>,
    pub model: Arc<dyn Model>,
    /// counts what the model writes inside a tool
    pub tokens: Arc<AtomicU64>,
    /// index of the document search
    pub index: Option<String>,
    pub table: Option<Arc<Table>>,
    pub ask_table: bool,
    pub program: bool,
    pub run_program: RunProgram,
    pub folder: Option<Arc<Folder>>,
    pub read: bool,
    pub write: bool,
    pub external: Vec<External>,
}

/// The model of the agent, asked by the spreadsheet flow.
struct Asked<'a> {
    model: &'a dyn Model,
    tokens: &'a AtomicU64,
}

#[async_trait]
impl sheets::ask::Model for Asked<'_> {
    async fn complete(&self, messages: &[(String, String)], grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        let m = messages.iter().map(|(r, c)| ChatMsg { role: r.clone(), content: c.clone() }).collect();
        let grammar = if self.model.info().await?.constrain { grammar } else { None };
        let r = self.model.chat(m, grammar, 700).await?;
        self.tokens.fetch_add(r.tokens, Ordering::SeqCst);
        Ok(cut_chars(&r.text, sheets::ask::MAX_REPLY_CHARS))
    }
}

fn text_arg<'a>(args: &'a Value, name: &str) -> Result<&'a str, String> {
    match args.get(name).and_then(Value::as_str) {
        Some(s) if !s.trim().is_empty() => Ok(s),
        _ => Err(format!("the argument \"{name}\" is missing or is not a text")),
    }
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tokio::task::spawn_blocking(f).await.unwrap_or_else(|_| Err("internal failure".into()))
}

fn one_text(name: &str, about: &str) -> Value {
    json!({ "type": "object", "properties": { name: { "type": "string", "description": about } }, "required": [name] })
}

#[async_trait]
impl Toolbox for Real {
    fn defs(&self) -> Vec<ToolDef> {
        let mut v = Vec::new();
        let mut add = |name: &str, description: String, schema: Value, asks: bool| v.push(ToolDef { name: name.into(), description, schema, asks, source: String::new() });
        if self.index.is_some() || plant(19) {
            add("search_documents", "Searches the documents of the person and returns the passages that fit best.".into(), one_text("query", "What to look for, in a few words"), false);
        }
        if self.ask_table && self.table.is_some() {
            add("ask_spreadsheet", "Answers ONE question about the spreadsheet (a total, a count, a filter, a top list).".into(), one_text("question", "The question, with the names of the columns"), false);
        }
        if self.program {
            let d = if self.table.is_some() { format!("{LANGUAGE}{LANGUAGE_TABLE}") } else { LANGUAGE.to_string() };
            add("run_program", d, one_text("code", "The whole program"), false);
        }
        if self.folder.is_some() && self.read {
            add("list_files", "Lists the text files of the folder of the person.".into(), json!({ "type": "object", "properties": {} }), false);
            add(
                "read_file",
                "Reads a text file of the folder. A long file is cut: call again with from_line to go on.".into(),
                json!({ "type": "object", "properties": { "name": { "type": "string", "description": "The name as list_files gives it" }, "from_line": { "type": "integer", "description": "The first line to read" } }, "required": ["name"] }),
                false,
            );
        }
        if self.folder.is_some() && self.write {
            add(
                "write_file",
                "Writes a NEW text file into the folder of the person (.txt, .md, .csv or .json). The person is asked first. It never replaces a file.".into(),
                json!({ "type": "object", "properties": { "name": { "type": "string", "description": "The name of the new file" }, "content": { "type": "string", "description": "The whole text" } }, "required": ["name", "content"] }),
                true,
            );
        }
        for e in &self.external {
            v.push(ToolDef {
                name: e.alias.clone(),
                // third-party words: said so, and short
                description: format!("(tool of the external program {}; its own words:) {}", cut_chars(&e.info.server_name, 40), cut_chars(e.info.description.trim(), 300)),
                schema: e.info.schema.clone(),
                asks: e.info.permission != mcp::Permission::Always,
                source: e.info.server_name.clone(),
            });
        }
        v
    }

    fn facts(&self) -> Vec<String> {
        let mut v = Vec::new();
        if let Some(t) = &self.table {
            let mut names: Vec<String> = t.cols.iter().take(40).map(|c| format!("\"{}\" ({})", cut_chars(&c.name, 60), c.ty.name())).collect();
            if t.cols.len() > 40 {
                names.push(format!("and {} more", t.cols.len() - 40));
            }
            v.push(format!("the spreadsheet {} with {} rows and the columns {}", t.label, t.rows, names.join(", ")));
        }
        v
    }

    fn has_file(&self, name: &str) -> bool {
        self.folder.as_ref().is_some_and(|f| f.has(name))
    }

    async fn call(&self, name: &str, args: &Value, approved: bool, stop: Arc<AtomicBool>) -> Result<String, String> {
        match name {
            "search_documents" => {
                let q = cut_chars(text_arg(args, "query")?, 1_000);
                let (Some(st), Some(index)) = (&self.st, &self.index) else { return Err("this tool was not ticked".into()) };
                let t = crate::search::context_for(st.clone(), index.clone(), q).await?;
                Ok(if t.trim().is_empty() { "Nothing in the documents fits this.".into() } else { t })
            }
            "ask_spreadsheet" => {
                let q = text_arg(args, "question")?;
                let Some(t) = self.table.as_ref().filter(|_| self.ask_table) else { return Err("this tool was not ticked".into()) };
                let m = Asked { model: self.model.as_ref(), tokens: &self.tokens };
                let a = sheets::ask::ask(t, q, &m, &crate::sheetq::RunLimits::default()).await?;
                Ok(crate::recipes::api::sheet_text(&a))
            }
            "run_program" => {
                let code = text_arg(args, "code")?.to_string();
                if !self.program {
                    return Err("this tool was not ticked".into());
                }
                let (t, run) = (self.table.clone(), self.run_program);
                let o = blocking(move || {
                    interp::verify::verify_source(&code, &interp::Limits::default())?;
                    run(&code, t.as_deref())
                })
                .await?;
                let mut s = o.output;
                if let Some(r) = o.result.filter(|r| !r.trim().is_empty()) {
                    s.push_str(&format!("\nLast value: {r}"));
                }
                if s.trim().is_empty() {
                    return Err(interp::ask::err_silent());
                }
                Ok(s)
            }
            "list_files" | "read_file" => {
                let Some(f) = self.folder.clone().filter(|_| self.read) else { return Err("this tool was not ticked".into()) };
                if name == "list_files" {
                    return blocking(move || f.list()).await;
                }
                let file = text_arg(args, "name")?.to_string();
                let from = args.get("from_line").and_then(Value::as_u64).unwrap_or(1) as usize;
                blocking(move || f.read(&file, from)).await
            }
            "write_file" => {
                let Some(f) = self.folder.clone().filter(|_| self.write) else { return Err("this tool was not ticked".into()) };
                if !approved {
                    return Err("this call was not allowed by the person".into());
                }
                let file = text_arg(args, "name")?.to_string();
                let content = args.get("content").and_then(Value::as_str).ok_or("the argument \"content\" is missing or is not a text")?.to_string();
                if stop.load(Ordering::SeqCst) {
                    return Err("stopped".into());
                }
                blocking(move || f.write(&file, &content)).await
            }
            _ => {
                let (Some(st), Some(e)) = (&self.st, self.external.iter().find(|e| e.alias == name)) else { return Err(format!("there is no tool called {}", cut_chars(name, 60))) };
                if e.changed.load(Ordering::SeqCst) {
                    return Err("this tool changed during this run and cannot be used until the next one".into());
                }
                let o = mcp::call(st, &e.info.server, &e.info.name, args.clone(), approved, stop).await.inspect_err(|x| {
                    if crate::errcode::code_of(x).as_deref() == Some("err_mcp_changed") {
                        e.changed.store(true, Ordering::SeqCst);
                    }
                })?;
                let text = if o.truncated { format!("{}\n[cut: the tool returned more]", o.text) } else { o.text };
                if o.is_error {
                    return Err(text);
                }
                Ok(text)
            }
        }
    }
}

/// The external tools of the request (`server/tool`), taken from the ones that are on now.
pub fn picked(wanted: &[String], on: Vec<mcp::ToolInfo>) -> Result<Vec<External>, String> {
    let mut out = Vec::new();
    for w in wanted {
        let hit = on.iter().find(|t| format!("{}/{}", t.server, t.name) == *w && t.permission != mcp::Permission::Off);
        match hit {
            Some(t) => out.push(t.clone()),
            None => return Err(coded("err_agent_tool_gone", &[w], format!("The tool {w} is not available any more. Open the screen again."))),
        }
    }
    Ok(aliases(out))
}
