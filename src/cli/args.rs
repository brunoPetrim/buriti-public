//! A small hand-written argument parser (no `clap`): the flags of each command come from the registry, so the parser, the help and
//! the screen know the same options.

use std::collections::HashMap;

use super::ctx::CliError;
use super::registry::{flag_spec, Command};

#[derive(Debug, Default, Clone)]
pub struct Args {
    pub pos: Vec<String>,
    flags: HashMap<String, Vec<String>>,
    pub help: bool,
}

impl Args {
    pub fn has(&self, name: &str) -> bool {
        self.flags.contains_key(name)
    }
    pub fn get(&self, name: &str) -> Option<&str> {
        self.flags.get(name).and_then(|v| v.last()).map(String::as_str)
    }
    /// Every value of a flag given more than once (`--preset a --preset b`), in the order written.
    pub fn all(&self, name: &str) -> Vec<&str> {
        self.flags.get(name).map(|v| v.iter().map(String::as_str).collect()).unwrap_or_default()
    }
    pub fn json(&self) -> bool {
        self.has("json")
    }
    /// A number flag; `Err` is a usage error.
    pub fn num<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, CliError> {
        match self.get(name) {
            None => Ok(None),
            Some(v) => v.trim().parse::<T>().map(Some).map_err(|_| CliError::usage(format!("--{name}: \"{v}\" is not a valid number"))),
        }
    }
    /// The `--port` flag as a port number.
    pub fn port(&self) -> Result<Option<u16>, CliError> {
        match self.num::<u16>("port")? {
            Some(p) if p < 1024 => Err(CliError::usage("--port: use a number from 1024 to 65535")),
            p => Ok(p),
        }
    }
    /// The positional words joined with spaces (a prompt written without quotes).
    pub fn rest_from(&self, first: usize) -> String {
        self.pos.iter().skip(first).cloned().collect::<Vec<_>>().join(" ")
    }
    pub fn needs(&self, n: usize, what: &str, usage: &str) -> Result<(), CliError> {
        if self.pos.len() < n {
            return Err(CliError::usage(format!("missing {what}. Usage: {usage}")));
        }
        Ok(())
    }
    pub fn max(&self, n: usize, usage: &str) -> Result<(), CliError> {
        if self.pos.len() > n {
            return Err(CliError::usage(format!("too many arguments. Usage: {usage}")));
        }
        Ok(())
    }
}

/// Parses the words after the command name. Unknown options are usage errors (never silently ignored).
pub fn parse(cmd: &Command, argv: &[String]) -> Result<Args, CliError> {
    let mut a = Args::default();
    let mut i = 0;
    let mut only_pos = false;
    while i < argv.len() {
        let w = &argv[i];
        i += 1;
        if only_pos || w == "-" || !w.starts_with('-') || is_number(w) {
            a.pos.push(w.clone());
            continue;
        }
        if w == "--" {
            only_pos = true;
            continue;
        }
        if w == "-h" {
            a.help = true;
            continue;
        }
        let Some(body) = w.strip_prefix("--") else {
            return Err(CliError::usage(format!("unknown option {w} for `{}` (only long options such as --json exist; see `buriti {} --help`)", cmd.name, cmd.name)));
        };
        let (name, inline) = match body.split_once('=') {
            Some((n, v)) => (n, Some(v.to_string())),
            None => (body, None),
        };
        let Some(spec) = flag_spec(cmd, name) else {
            return Err(CliError::usage(format!("unknown option --{name} for `{}`; see `buriti {} --help`", cmd.name, cmd.name)));
        };
        if name == "help" {
            a.help = true;
            continue;
        }
        if spec.arg.is_empty() {
            if inline.is_some() {
                return Err(CliError::usage(format!("--{name} takes no value")));
            }
            a.flags.entry(name.to_string()).or_default();
            continue;
        }
        let val = match inline {
            Some(v) => v,
            None => {
                let Some(next) = argv.get(i).filter(|n| !n.starts_with("--")) else {
                    return Err(CliError::usage(format!("--{name} needs a value {}", spec.arg)));
                };
                i += 1;
                next.clone()
            }
        };
        a.flags.entry(name.to_string()).or_default().push(val);
    }
    Ok(a)
}

fn is_number(w: &str) -> bool {
    w.len() > 1 && w.starts_with('-') && w[1..].parse::<f64>().is_ok()
}

/// Splits a line of the prompt into words: whitespace separates, single or double quotes group (no escapes: Windows paths use `\`).
pub fn split_line(line: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    for ch in line.chars() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                    in_word = true;
                } else if ch.is_whitespace() {
                    if in_word {
                        out.push(std::mem::take(&mut cur));
                        in_word = false;
                    }
                } else {
                    cur.push(ch);
                    in_word = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err("unbalanced quote".into());
    }
    if in_word {
        out.push(cur);
    }
    Ok(out)
}
