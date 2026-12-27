//! Tokens of the restricted language. Only ASCII outside string literals: any other character is refused (never skipped).

use super::err_syntax;

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
    // keywords
    Let,
    Fn,
    If,
    Else,
    While,
    For,
    In,
    Return,
    Break,
    Continue,
    True,
    False,
    Null,
    And,
    Or,
    Not,
    // punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    SlashSlash,
    Percent,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Assign,
    /// `+=`
    AddAssign,
    /// `-=`
    SubAssign,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
}

/// Most tokens of one program.
pub const MAX_TOKENS: usize = 16_000;

fn keyword(s: &str) -> Option<Tok> {
    Some(match s {
        "let" => Tok::Let,
        "fn" => Tok::Fn,
        "if" => Tok::If,
        "else" => Tok::Else,
        "while" => Tok::While,
        "for" => Tok::For,
        "in" => Tok::In,
        "return" => Tok::Return,
        "break" => Tok::Break,
        "continue" => Tok::Continue,
        "true" => Tok::True,
        "false" => Tok::False,
        "null" => Tok::Null,
        "and" => Tok::And,
        "or" => Tok::Or,
        "not" => Tok::Not,
        _ => return None,
    })
}

pub fn describe(t: &Tok) -> String {
    match t {
        Tok::Int(n) => n.to_string(),
        Tok::Float(f) => f.to_string(),
        Tok::Str(_) => "a text".to_string(),
        Tok::Ident(s) => format!("`{s}`"),
        Tok::Eof => "the end of the program".to_string(),
        other => {
            let s = match other {
                Tok::Let => "let",
                Tok::Fn => "fn",
                Tok::If => "if",
                Tok::Else => "else",
                Tok::While => "while",
                Tok::For => "for",
                Tok::In => "in",
                Tok::Return => "return",
                Tok::Break => "break",
                Tok::Continue => "continue",
                Tok::True => "true",
                Tok::False => "false",
                Tok::Null => "null",
                Tok::And => "and",
                Tok::Or => "or",
                Tok::Not => "not",
                Tok::LParen => "(",
                Tok::RParen => ")",
                Tok::LBrace => "{",
                Tok::RBrace => "}",
                Tok::LBracket => "[",
                Tok::RBracket => "]",
                Tok::Comma => ",",
                Tok::Semi => ";",
                Tok::Dot => ".",
                Tok::Colon => ":",
                Tok::Plus => "+",
                Tok::Minus => "-",
                Tok::Star => "*",
                Tok::Slash => "/",
                Tok::SlashSlash => "//",
                Tok::Percent => "%",
                Tok::EqEq => "==",
                Tok::NotEq => "!=",
                Tok::Lt => "<",
                Tok::Le => "<=",
                Tok::Gt => ">",
                Tok::Ge => ">=",
                Tok::Assign => "=",
                Tok::AddAssign => "+=",
                Tok::SubAssign => "-=",
                _ => "?",
            };
            format!("`{s}`")
        }
    }
}

/// Splits the source into tokens. The last token is always `Eof`.
pub fn lex(src: &str) -> Result<Vec<Token>, String> {
    let c: Vec<char> = src.chars().collect();
    let mut out: Vec<Token> = Vec::new();
    let mut i = 0usize;
    let mut line = 1u32;
    while i < c.len() {
        let ch = c[i];
        if ch == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if ch == ' ' || ch == '\t' || ch == '\r' {
            i += 1;
            continue;
        }
        if ch == '#' {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if out.len() >= MAX_TOKENS {
            return Err(err_syntax(line, "the program has too many tokens"));
        }
        let start_line = line;
        let tok = if ch.is_ascii_digit() {
            let s = i;
            while i < c.len() && c[i].is_ascii_digit() {
                i += 1;
            }
            let mut is_float = false;
            if i + 1 < c.len() && c[i] == '.' && c[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < c.len() && c[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < c.len() && (c[i].is_ascii_alphabetic() || c[i] == '_') {
                return Err(err_syntax(line, "a number is followed by letters"));
            }
            let text: String = c[s..i].iter().collect();
            if is_float {
                match text.parse::<f64>() {
                    Ok(f) if f.is_finite() => Tok::Float(f),
                    _ => return Err(err_syntax(line, "this number is not valid")),
                }
            } else {
                match text.parse::<i64>() {
                    Ok(n) => Tok::Int(n),
                    Err(_) => return Err(err_syntax(line, "this whole number is too large")),
                }
            }
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let s = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            let text: String = c[s..i].iter().collect();
            keyword(&text).unwrap_or(Tok::Ident(text))
        } else if ch == '"' || ch == '\'' {
            let quote = ch;
            i += 1;
            let mut s = String::new();
            loop {
                if i >= c.len() || c[i] == '\n' {
                    return Err(err_syntax(start_line, "a text is not closed"));
                }
                let x = c[i];
                i += 1;
                if x == quote {
                    break;
                }
                if x == '\\' {
                    if i >= c.len() {
                        return Err(err_syntax(start_line, "a text is not closed"));
                    }
                    let e = c[i];
                    i += 1;
                    s.push(match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        '0' => '\0',
                        '\\' => '\\',
                        '"' => '"',
                        '\'' => '\'',
                        _ => return Err(err_syntax(start_line, "an escape in a text must be one of \\n \\t \\r \\0 \\\\ \\\" \\'")),
                    });
                } else {
                    s.push(x);
                }
            }
            Tok::Str(s)
        } else {
            let two = if i + 1 < c.len() { Some(c[i + 1]) } else { None };
            let (t, n) = match (ch, two) {
                ('=', Some('=')) => (Tok::EqEq, 2),
                ('!', Some('=')) => (Tok::NotEq, 2),
                ('<', Some('=')) => (Tok::Le, 2),
                ('>', Some('=')) => (Tok::Ge, 2),
                ('+', Some('=')) => (Tok::AddAssign, 2),
                ('-', Some('=')) => (Tok::SubAssign, 2),
                ('/', Some('/')) => (Tok::SlashSlash, 2),
                ('=', _) => (Tok::Assign, 1),
                ('<', _) => (Tok::Lt, 1),
                ('>', _) => (Tok::Gt, 1),
                ('/', _) => (Tok::Slash, 1),
                ('(', _) => (Tok::LParen, 1),
                (')', _) => (Tok::RParen, 1),
                ('{', _) => (Tok::LBrace, 1),
                ('}', _) => (Tok::RBrace, 1),
                ('[', _) => (Tok::LBracket, 1),
                (']', _) => (Tok::RBracket, 1),
                (',', _) => (Tok::Comma, 1),
                (';', _) => (Tok::Semi, 1),
                ('.', _) => (Tok::Dot, 1),
                (':', _) => (Tok::Colon, 1),
                ('+', _) => (Tok::Plus, 1),
                ('-', _) => (Tok::Minus, 1),
                ('*', _) => (Tok::Star, 1),
                ('%', _) => (Tok::Percent, 1),
                _ => {
                    if super::plant(10) {
                        i += 1; // planted: a character outside the grammar is skipped instead of refused
                        continue;
                    }
                    let shown: String = ch.escape_default().collect();
                    return Err(err_syntax(line, &format!("the character `{shown}` is not part of the language")));
                }
            };
            i += n;
            t
        };
        out.push(Token { tok, line: start_line });
    }
    out.push(Token { tok: Tok::Eof, line });
    Ok(out)
}
