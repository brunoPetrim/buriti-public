//! A Jinja interpreter in pure Rust (no crate, no C), made to render the `tokenizer.chat_template` string stored in a GGUF file.
//!
//! What it is for: a model whose chat template has no hand-written builder in `src/native` can still chat on the first day, through
//! `native::chat_generic` (a FALLBACK; the hand-written builders are untouched). What it is not: a general Jinja engine. It has no
//! file, network, process or environment access; `include`, `import`, `extends`, `from` and `block` are refused with a clear error; every
//! render has a step budget, an output cap, a loop-iteration cap and a nesting cap; all arithmetic is checked; errors carry the line
//! and column. See `docs/DECISIONS.md` (the entry of the Jinja interpreter) for the feature table and what is not supported.
//!
//! User text never becomes a special token: strings that come from the caller's data are TAGGED as data (`JStr`) and the tags are
//! followed through concatenation, slicing, `trim`, `split`, `join` and the output; everything else is conservative (see `jstr.rs`).
//!
//! Whitespace follows llama.cpp's minja for chat templates: `trim_blocks` and `lstrip_blocks` on, `keep_trailing_newline` off.
//! `tojson` keeps the insertion order of the keys and writes `, ` and `: ` between items (`,\n` with `indent`).

#![allow(dead_code, unused_imports)]

mod ast;
mod builtins;
mod error;
mod eval;
mod jstr;
mod lexer;
mod methods;
mod parser;
mod plants;
mod value;

#[cfg(test)]
mod fixture_tests;
#[cfg(test)]
mod a44_prefix_tests;
#[cfg(test)]
mod tests;

pub(crate) use plants::plant;

pub use error::{ErrKind, JResult, JinjaError};
pub use eval::{render_str, Civil, Limits, RenderOptions, Template};
pub use jstr::JStr;
pub use value::{dump_json, from_json_str, from_serde, Dict, JsonOpts, Value};
