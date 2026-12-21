//! Two lexers: `split_template` cuts a template into text, `{{ }}` and `{% %}` chunks applying the whitespace rules of Jinja as llama.cpp's
//! minja sets them (`trim_blocks`, `lstrip_blocks`, no trailing newline kept, `-` and `+` flags, `{% raw %}`), and `lex_expr` turns the
//! inside of a tag into tokens.

use super::error::{JResult, JinjaError};
use super::plant;

/// Refuses absurd templates before any work is done.
pub const MAX_TEMPLATE_BYTES: usize = 1_000_000;
const MAX_CHUNKS: usize = 200_000;

#[derive(Debug, Clone)]
pub enum ChunkKind {
    Text(String),
    Var(String),
    Block(String),
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub kind: ChunkKind,
    /// Position of the first char of the chunk's text / body (1-based).
    pub line: u32,
    pub col: u32,
}

fn line_starts(src: &str) -> Vec<usize> {
    let mut v = vec![0usize];
    for (i, b) in src.bytes().enumerate() {
        if b == b'\n' {
            v.push(i + 1);
        }
    }
    v
}

fn lc(starts: &[usize], off: usize) -> (u32, u32) {
    let i = match starts.binary_search(&off) {
        Ok(i) => i,
        Err(i) => i.saturating_sub(1),
    };
    ((i + 1) as u32, (off - starts[i] + 1) as u32)
}

/// `{%- endraw -%}` at `q` (the index of the `{`): returns (strip_before, index after the tag, strip_after, plus_after).
fn match_endraw(src: &str, q: usize) -> Option<(bool, usize, bool, bool)> {
    let b = src.as_bytes();
    if !(q + 1 < b.len() && b[q] == b'{' && b[q + 1] == b'%') {
        return None;
    }
    let mut i = q + 2;
    let mut strip_before = false;
    if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
        strip_before = b[i] == b'-';
        i += 1;
    }
    let rest = &src[i..];
    let t = rest.trim_start();
    i += rest.len() - t.len();
    let t = t.strip_prefix("endraw")?;
    i += "endraw".len();
    let rest = t;
    let t2 = rest.trim_start();
    i += rest.len() - t2.len();
    let mut strip_after = false;
    let mut plus_after = false;
    if t2.starts_with('-') {
        strip_after = true;
        i += 1;
    } else if t2.starts_with('+') {
        plus_after = true;
        i += 1;
    }
    if src[i..].starts_with("%}") {
        Some((strip_before, i + 2, strip_after, plus_after))
    } else {
        None
    }
}

/// Cuts the template into chunks. `trim_blocks` and `lstrip_blocks` are always on (what llama.cpp uses for chat templates); a single
/// newline at the very end of the template is dropped (`keep_trailing_newline` off).
pub fn split_template(src_in: &str) -> JResult<Vec<Chunk>> {
    if src_in.len() > MAX_TEMPLATE_BYTES {
        return Err(JinjaError::limit(format!("the template is larger than {MAX_TEMPLATE_BYTES} bytes")));
    }
    let trim_blocks = !plant(11);
    let lstrip_blocks = true;
    let mut src: &str = src_in;
    if let Some(s) = src.strip_suffix("\r\n") {
        src = s;
    } else if let Some(s) = src.strip_suffix('\n') {
        src = s;
    }
    let starts = line_starts(src);
    let b = src.as_bytes();
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut pos = 0usize;
    loop {
        if chunks.len() > MAX_CHUNKS {
            return Err(JinjaError::limit("the template has too many tags"));
        }
        // the next opener
        let mut next: Option<(usize, u8)> = None;
        let mut j = pos;
        while j + 1 < b.len() {
            if b[j] == b'{' && (b[j + 1] == b'{' || b[j + 1] == b'%' || b[j + 1] == b'#') {
                next = Some((j, b[j + 1]));
                break;
            }
            j += 1;
        }
        let (idx, kind_ch) = match next {
            None => {
                if pos < b.len() {
                    let (line, col) = lc(&starts, pos);
                    chunks.push(Chunk { kind: ChunkKind::Text(src[pos..].to_string()), line, col });
                }
                break;
            }
            Some(x) => x,
        };
        let mut body_start = idx + 2;
        let mut strip_before = false;
        let mut plus_before = false;
        if body_start < b.len() {
            if b[body_start] == b'-' {
                strip_before = true;
                body_start += 1;
            } else if b[body_start] == b'+' && kind_ch != b'{' {
                plus_before = true;
                body_start += 1;
            }
        }
        // whitespace rules on the text before the tag
        let mut text: &str = &src[pos..idx];
        if strip_before {
            text = if plant(3) { text.trim_start() } else { text.trim_end() };
        } else if lstrip_blocks && kind_ch != b'{' && !plus_before {
            let l_pos = text.rfind('\n').map(|p| p + 1).unwrap_or(0);
            let at_line_start = l_pos > 0 || pos == 0 || b[pos - 1] == b'\n';
            if at_line_start && text[l_pos..].chars().all(|c| c == ' ' || c == '\t') {
                text = &text[..l_pos];
            }
        }
        if !text.is_empty() {
            let (line, col) = lc(&starts, pos);
            chunks.push(Chunk { kind: ChunkKind::Text(text.to_string()), line, col });
        }
        // the end of the tag, aware of strings and brackets
        let (tag_line, tag_col) = lc(&starts, idx);
        let mut end_at: Option<usize> = None;
        if kind_ch == b'#' {
            end_at = src[body_start..].find("#}").map(|p| body_start + p);
        } else {
            let mut depth: i32 = 0;
            let mut quote: u8 = 0;
            let mut k = body_start;
            while k < b.len() {
                let c = b[k];
                if quote != 0 {
                    if c == b'\\' {
                        k += 2;
                        continue;
                    }
                    if c == quote {
                        quote = 0;
                    }
                    k += 1;
                    continue;
                }
                match c {
                    b'\'' | b'"' => quote = c,
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' => depth = (depth - 1).max(0),
                    b'}' => {
                        if kind_ch == b'{' && depth == 0 && k + 1 < b.len() && b[k + 1] == b'}' {
                            end_at = Some(k);
                            break;
                        }
                        depth = (depth - 1).max(0);
                    }
                    b'%' => {
                        if kind_ch == b'%' && depth == 0 && k + 1 < b.len() && b[k + 1] == b'}' {
                            end_at = Some(k);
                            break;
                        }
                    }
                    _ => {}
                }
                k += 1;
            }
        }
        let e = match end_at {
            Some(e) => e,
            None => {
                let what = match kind_ch {
                    b'{' => "'{{' is never closed with '}}'",
                    b'%' => "'{%' is never closed with '%}'",
                    _ => "'{#' is never closed with '#}'",
                };
                return Err(JinjaError::syntax(what, tag_line, tag_col));
            }
        };
        let mut body_end = e;
        let mut strip_after = false;
        let mut plus_after = false;
        if body_end > body_start {
            match b[body_end - 1] {
                b'-' => {
                    strip_after = true;
                    body_end -= 1;
                }
                b'+' if kind_ch != b'{' => {
                    plus_after = true;
                    body_end -= 1;
                }
                _ => {}
            }
        }
        let body = &src[body_start..body_end];
        let (body_line, body_col) = lc(&starts, body_start);
        let mut npos = e + 2;
        let apply_after = |npos: &mut usize, strip_after: bool, plus_after: bool| {
            if strip_after {
                let rest = &src[*npos..];
                let t = rest.trim_start();
                *npos += rest.len() - t.len();
            } else if trim_blocks && kind_ch != b'{' && !plus_after {
                if src[*npos..].starts_with("\r\n") {
                    *npos += 2;
                } else if src[*npos..].starts_with('\n') {
                    *npos += 1;
                }
            }
        };
        match kind_ch {
            b'#' => {
                apply_after(&mut npos, strip_after, plus_after);
            }
            b'{' => {
                apply_after(&mut npos, strip_after, plus_after);
                chunks.push(Chunk { kind: ChunkKind::Var(body.to_string()), line: body_line, col: body_col });
            }
            _ => {
                if body.trim() == "raw" {
                    apply_after(&mut npos, strip_after, plus_after);
                    // find the matching endraw
                    let mut q = npos;
                    let mut found: Option<(usize, (bool, usize, bool, bool))> = None;
                    while q + 1 < b.len() {
                        if b[q] == b'{' && b[q + 1] == b'%' {
                            if let Some(m) = match_endraw(src, q) {
                                found = Some((q, m));
                                break;
                            }
                        }
                        q += 1;
                    }
                    match found {
                        None => return Err(JinjaError::syntax("'{% raw %}' is never closed with '{% endraw %}'", tag_line, tag_col)),
                        Some((q, (sb, after, sa, pa))) => {
                            let mut raw = &src[npos..q];
                            if sb {
                                raw = raw.trim_end();
                            }
                            if !raw.is_empty() {
                                let (line, col) = lc(&starts, npos);
                                chunks.push(Chunk { kind: ChunkKind::Text(raw.to_string()), line, col });
                            }
                            npos = after;
                            apply_after(&mut npos, sa, pa);
                        }
                    }
                } else {
                    apply_after(&mut npos, strip_after, plus_after);
                    chunks.push(Chunk { kind: ChunkKind::Block(body.to_string()), line: body_line, col: body_col });
                }
            }
        }
        pos = npos;
    }
    Ok(chunks)
}

// ------------------------------------------------------------------------------------------------ expression tokens

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Name(String),
    Int(i64),
    Float(f64),
    Str(String),
    Op(&'static str),
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
    pub col: u32,
}

const OPS2: [&str; 6] = ["**", "//", "==", "!=", "<=", ">="];
const OPS1: [&str; 19] = ["+", "-", "*", "/", "%", "~", "<", ">", "=", "|", ".", ",", ":", "(", ")", "[", "]", "{", "}"];

fn static_op(s: &str) -> Option<&'static str> {
    for o in OPS2.iter().chain(OPS1.iter()) {
        if *o == s {
            return Some(*o);
        }
    }
    None
}

/// Python-style escapes of a string literal.
fn unescape(raw: &str) -> Result<String, String> {
    let mut out = String::with_capacity(raw.len());
    let mut it = raw.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let e = match it.next() {
            Some(e) => e,
            None => {
                out.push('\\');
                break;
            }
        };
        match e {
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'v' => out.push('\u{b}'),
            'a' => out.push('\u{7}'),
            '\n' => {}
            'x' | 'u' | 'U' => {
                let n = match e {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let mut hex = String::new();
                for _ in 0..n {
                    match it.peek() {
                        Some(h) if h.is_ascii_hexdigit() => {
                            hex.push(*h);
                            it.next();
                        }
                        _ => break,
                    }
                }
                if hex.len() != n {
                    return Err(format!("truncated \\{e} escape in a string"));
                }
                let cp = u32::from_str_radix(&hex, 16).map_err(|_| "bad escape".to_string())?;
                out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
            }
            '0'..='7' => {
                let mut v = e.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match it.peek() {
                        Some(d) if ('0'..='7').contains(d) => {
                            v = v * 8 + d.to_digit(8).unwrap_or(0);
                            it.next();
                        }
                        _ => break,
                    }
                }
                out.push(char::from_u32(v).unwrap_or('\u{fffd}'));
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Ok(out)
}

/// Tokenizes the inside of a tag. `line0`/`col0` is the position of the first char of `body`.
pub fn lex_expr(body: &str, line0: u32, col0: u32) -> JResult<Vec<Token>> {
    let chars: Vec<char> = body.chars().collect();
    let mut toks: Vec<Token> = Vec::new();
    let mut i = 0usize;
    let mut line = line0;
    let mut col = col0;
    let adv = |i: &mut usize, line: &mut u32, col: &mut u32, n: usize, chars: &[char]| {
        for _ in 0..n {
            if *i < chars.len() {
                if chars[*i] == '\n' {
                    *line += 1;
                    *col = 1;
                } else {
                    *col += 1;
                }
                *i += 1;
            }
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            adv(&mut i, &mut line, &mut col, 1, &chars);
            continue;
        }
        let (tl, tc) = (line, col);
        if c.is_alphabetic() || c == '_' {
            let mut j = i;
            while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                j += 1;
            }
            let name: String = chars[i..j].iter().collect();
            let n_adv = j - i;
            adv(&mut i, &mut line, &mut col, n_adv, &chars);
            toks.push(Token { tok: Tok::Name(name), line: tl, col: tc });
        } else if c.is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            let mut is_float = false;
            if j + 1 < chars.len() && chars[j] == '.' && chars[j + 1].is_ascii_digit() {
                is_float = true;
                j += 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
            }
            if j < chars.len() && (chars[j] == 'e' || chars[j] == 'E') {
                let mut k = j + 1;
                if k < chars.len() && (chars[k] == '+' || chars[k] == '-') {
                    k += 1;
                }
                if k < chars.len() && chars[k].is_ascii_digit() {
                    while k < chars.len() && chars[k].is_ascii_digit() {
                        k += 1;
                    }
                    is_float = true;
                    j = k;
                }
            }
            let text: String = chars[i..j].iter().collect();
            let n_adv = j - i;
            adv(&mut i, &mut line, &mut col, n_adv, &chars);
            if is_float {
                let f: f64 = text.parse().map_err(|_| JinjaError::syntax(format!("bad number '{text}'"), tl, tc))?;
                toks.push(Token { tok: Tok::Float(f), line: tl, col: tc });
            } else {
                match text.parse::<i64>() {
                    Ok(v) => toks.push(Token { tok: Tok::Int(v), line: tl, col: tc }),
                    Err(_) => return Err(JinjaError::syntax(format!("integer literal '{text}' is too large"), tl, tc)),
                }
            }
        } else if c == '\'' || c == '"' {
            let mut j = i + 1;
            let mut closed = false;
            while j < chars.len() {
                if chars[j] == '\\' {
                    j += 2;
                    continue;
                }
                if chars[j] == c {
                    closed = true;
                    break;
                }
                j += 1;
            }
            if !closed {
                return Err(JinjaError::syntax("a string literal is never closed", tl, tc));
            }
            let raw: String = chars[i + 1..j].iter().collect();
            let s = unescape(&raw).map_err(|m| JinjaError::syntax(m, tl, tc))?;
            let n_adv = j + 1 - i;
            adv(&mut i, &mut line, &mut col, n_adv, &chars);
            toks.push(Token { tok: Tok::Str(s), line: tl, col: tc });
        } else {
            let two: String = chars[i..(i + 2).min(chars.len())].iter().collect();
            let one: String = c.to_string();
            if let Some(op) = static_op(&two).filter(|_| two.chars().count() == 2) {
                adv(&mut i, &mut line, &mut col, 2, &chars);
                toks.push(Token { tok: Tok::Op(op), line: tl, col: tc });
            } else if let Some(op) = static_op(&one) {
                adv(&mut i, &mut line, &mut col, 1, &chars);
                toks.push(Token { tok: Tok::Op(op), line: tl, col: tc });
            } else {
                return Err(JinjaError::syntax(format!("unexpected character '{c}'"), tl, tc));
            }
        }
    }
    toks.push(Token { tok: Tok::Eof, line, col });
    Ok(toks)
}
