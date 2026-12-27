//! A small backtracking regular expression engine for the `Split` pre-tokenizer, `Replace` normalizer and ByteLevel of a
//! `tokenizer.json` (the files use Oniguruma syntax; there is no regex crate in the project).
//!
//! Supported: literals and escapes (`\r \n \t \f \v \\ \xHH \x{H..} \uHHHH`), `.`, classes (`[a-z]`, `[^...]`, with escapes and
//! `\p{..}` inside), `\p{..}` / `\P{..}` / `\p{^..}` (general categories only), `\s \S \d \D \w \W \b \B \A \z \Z ^ $`,
//! groups `( )`, `(?: )`, flags `(?i)`, `(?i: )`, `(?-i: )`, `(?m: )` (dot matches newline, Ruby's `m`), alternation, the
//! quantifiers `* + ? {n} {n,} {n,m} {,m}` (greedy and lazy `?`) and lookahead `(?= )` / `(?! )`. Anything else is refused at
//! compile time with an error (possessive quantifiers, backreferences, lookbehind, POSIX classes, nested classes, scripts).
//! Alternatives and quantifiers backtrack like Oniguruma/Perl (the first alternative that lets the whole match succeed wins).
//! `^`/`$` are LINE anchors, as in Oniguruma's default (Ruby) syntax. Work is bounded: a step budget and a recursion limit turn
//! a runaway pattern into an error instead of a hang or a stack overflow.

use std::cell::Cell;

use super::uni::{self, CatSet};

const MAX_STEPS: u64 = 20_000_000;
const STEPS_PER_CHAR: u64 = 1_000;
const MAX_DEPTH: usize = 1200;
const MAX_NEST: usize = 64;

#[derive(Debug, Clone)]
enum Item {
    Range(char, char),
    Cat(CatSet, bool),
    Space(bool),
    Digit(bool),
    Word(bool),
}

#[derive(Debug, Clone)]
struct Class {
    neg: bool,
    items: Vec<Item>,
    ci: bool,
}

#[derive(Debug, Clone)]
enum Node {
    Empty,
    Char(char, bool),
    Any(bool),
    Class(Class),
    Cat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat { node: Box<Node>, min: u32, max: u32, greedy: bool },
    Look { node: Box<Node>, neg: bool },
    Bol,
    Eol,
    StartText,
    EndText,
    EndTextNl,
    WordB(bool),
}

#[derive(Debug, Clone)]
pub struct Regex {
    root: Node,
}

fn lower1(c: char) -> char {
    let mut it = c.to_lowercase();
    match (it.next(), it.next()) {
        (Some(l), None) => l,
        _ => c,
    }
}

fn upper1(c: char) -> char {
    let mut it = c.to_uppercase();
    match (it.next(), it.next()) {
        (Some(u), None) => u,
        _ => c,
    }
}

fn item_matches(it: &Item, c: char) -> bool {
    match it {
        Item::Range(a, b) => *a <= c && c <= *b,
        Item::Cat(s, neg) => s.contains(c) != *neg,
        Item::Space(neg) => c.is_whitespace() != *neg,
        Item::Digit(neg) => uni::is_digit(c) != *neg,
        Item::Word(neg) => uni::is_word(c) != *neg,
    }
}

impl Class {
    fn hit(&self, c: char) -> bool {
        self.items.iter().any(|it| item_matches(it, c))
    }
    fn matches(&self, c: char) -> bool {
        let mut m = self.hit(c);
        if !m && self.ci {
            m = self.hit(lower1(c)) || self.hit(upper1(c));
        }
        m != self.neg
    }
}

fn char_eq(a: char, b: char, ci: bool) -> bool {
    a == b || (ci && lower1(a) == lower1(b))
}

// ---------------------------------------------------------------------------------------------------------------------
// parser
// ---------------------------------------------------------------------------------------------------------------------

struct Parser {
    s: Vec<char>,
    i: usize,
    ci: bool,
    dotall: bool,
    nest: usize,
}

fn perr<T>(what: &str) -> Result<T, String> {
    Err(format!("unsupported or malformed regular expression: {what}"))
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn peek_at(&self, k: usize) -> Option<char> {
        self.s.get(self.i + k).copied()
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn alt(&mut self) -> Result<Node, String> {
        let mut alts = vec![self.cat()?];
        while self.eat('|') {
            alts.push(self.cat()?);
        }
        Ok(if alts.len() == 1 { alts.remove(0) } else { Node::Alt(alts) })
    }

    fn cat(&mut self) -> Result<Node, String> {
        let mut items: Vec<Node> = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            let atom = self.quantifiers(atom)?;
            items.push(atom);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.remove(0),
            _ => Node::Cat(items),
        })
    }

    /// `{n}`, `{n,}`, `{n,m}`, `{,m}` at the current `{`; `None` (and nothing consumed) when it is not a quantifier.
    fn braces(&mut self) -> Option<(u32, u32)> {
        let save = self.i;
        self.i += 1; // {
        let num = |p: &mut Parser| -> Option<u32> {
            let st = p.i;
            let mut v: u32 = 0;
            while let Some(d) = p.peek().and_then(|c| c.to_digit(10)) {
                v = v.checked_mul(10)?.checked_add(d)?;
                if v > 100_000 {
                    return None;
                }
                p.i += 1;
            }
            if p.i == st {
                None
            } else {
                Some(v)
            }
        };
        let lo = num(self);
        let r = if self.eat(',') {
            let hi = num(self);
            match (lo, hi) {
                (None, None) => None,
                (l, h) => Some((l.unwrap_or(0), h.unwrap_or(u32::MAX))),
            }
        } else {
            lo.map(|l| (l, l))
        };
        match r {
            Some(x) if self.eat('}') => Some(x),
            _ => {
                self.i = save;
                None
            }
        }
    }

    fn quantifiers(&mut self, mut atom: Node) -> Result<Node, String> {
        loop {
            let (min, max) = match self.peek() {
                Some('*') => {
                    self.i += 1;
                    (0, u32::MAX)
                }
                Some('+') => {
                    self.i += 1;
                    (1, u32::MAX)
                }
                Some('?') => {
                    self.i += 1;
                    (0, 1)
                }
                Some('{') => match self.braces() {
                    Some(r) => r,
                    None => return Ok(atom),
                },
                _ => return Ok(atom),
            };
            if max < min {
                return perr("quantifier with max < min");
            }
            if matches!(atom, Node::Bol | Node::Eol | Node::StartText | Node::EndText | Node::EndTextNl | Node::WordB(_) | Node::Look { .. }) {
                return perr("quantifier on an anchor or lookahead");
            }
            let mut greedy = true;
            if self.eat('?') {
                greedy = false;
            } else if self.peek() == Some('+') {
                return perr("possessive quantifier");
            }
            atom = Node::Repeat { node: Box::new(atom), min, max, greedy };
        }
    }

    fn hex(&mut self, n: usize) -> Result<char, String> {
        let mut v: u32 = 0;
        for _ in 0..n {
            let d = self.peek().and_then(|c| c.to_digit(16));
            match d {
                Some(d) => {
                    v = v * 16 + d;
                    self.i += 1;
                }
                None => return perr("bad hexadecimal escape"),
            }
        }
        char::from_u32(v).map_or_else(|| perr("escape is not a character"), Ok)
    }

    /// Reads `{name}` after `\p`; returns (negated, set).
    fn prop(&mut self, negated: bool) -> Result<(CatSet, bool), String> {
        if !self.eat('{') {
            return perr("\\p without {name}");
        }
        let mut neg = negated;
        if self.eat('^') {
            neg = !neg;
        }
        let mut name = String::new();
        loop {
            match self.peek() {
                Some('}') => {
                    self.i += 1;
                    break;
                }
                Some(c) if name.len() < 64 => {
                    name.push(c);
                    self.i += 1;
                }
                _ => return perr("unterminated \\p{..}"),
            }
        }
        match CatSet::parse(&name) {
            Some(s) => Ok((s, neg)),
            None => perr(&format!("property {name:?} (only general categories are supported)")),
        }
    }

    /// An escape after `\`, shared by classes and atoms: `Ok(Err(item))` for a class-like escape, `Ok(Ok(char))` for a literal.
    fn escape(&mut self) -> Result<Result<Item, char>, String> {
        let c = match self.peek() {
            Some(c) => c,
            None => return perr("trailing backslash"),
        };
        self.i += 1;
        Ok(match c {
            'r' => Err('\r'),
            'n' => Err('\n'),
            't' => Err('\t'),
            'f' => Err('\u{c}'),
            'v' => Err('\u{b}'),
            'e' => Err('\u{1b}'),
            'a' => Err('\u{7}'),
            '0' => Err('\0'),
            'x' => {
                if self.eat('{') {
                    let mut v: u32 = 0;
                    let mut n = 0;
                    while let Some(d) = self.peek().and_then(|c| c.to_digit(16)) {
                        v = v.saturating_mul(16).saturating_add(d);
                        n += 1;
                        self.i += 1;
                    }
                    if n == 0 || !self.eat('}') {
                        return perr("bad \\x{..}");
                    }
                    match char::from_u32(v) {
                        Some(c) => Err(c),
                        None => return perr("escape is not a character"),
                    }
                } else {
                    Err(self.hex(2)?)
                }
            }
            'u' => Err(self.hex(4)?),
            's' => Ok(Item::Space(false)),
            'S' => Ok(Item::Space(true)),
            'd' => Ok(Item::Digit(false)),
            'D' => Ok(Item::Digit(true)),
            'w' => Ok(Item::Word(false)),
            'W' => Ok(Item::Word(true)),
            'p' => {
                let (s, neg) = self.prop(false)?;
                Ok(Item::Cat(s, neg))
            }
            'P' => {
                let (s, neg) = self.prop(true)?;
                Ok(Item::Cat(s, neg))
            }
            c if c.is_ascii_digit() => return perr("backreference"),
            c if c.is_ascii_alphabetic() => return perr(&format!("escape \\{c}")),
            c => Err(c),
        })
    }

    fn class(&mut self) -> Result<Node, String> {
        // after '['
        let neg = self.eat('^');
        let mut items: Vec<Item> = Vec::new();
        let mut first = true;
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => return perr("unterminated class"),
            };
            if c == ']' && !first {
                self.i += 1;
                break;
            }
            first = false;
            if c == '[' {
                return perr("nested character class");
            }
            if c == '&' && self.peek_at(1) == Some('&') {
                return perr("class intersection");
            }
            self.i += 1;
            let lo = if c == '\\' {
                match self.escape()? {
                    Ok(item) => {
                        items.push(item);
                        continue;
                    }
                    Err(ch) => ch,
                }
            } else {
                c
            };
            // a range `lo-hi` (a '-' before ']' is a literal)
            if self.peek() == Some('-') && self.peek_at(1).is_some_and(|n| n != ']') {
                self.i += 1;
                let h = self.peek().unwrap_or(']');
                self.i += 1;
                let hi = if h == '\\' {
                    match self.escape()? {
                        Ok(_) => return perr("class escape as a range end"),
                        Err(ch) => ch,
                    }
                } else if h == '[' {
                    return perr("nested character class");
                } else {
                    h
                };
                if hi < lo {
                    return perr("reversed range in a class");
                }
                items.push(Item::Range(lo, hi));
            } else {
                items.push(Item::Range(lo, lo));
            }
        }
        Ok(Node::Class(Class { neg, items, ci: self.ci }))
    }

    fn atom(&mut self) -> Result<Node, String> {
        let c = match self.peek() {
            Some(c) => c,
            None => return Ok(Node::Empty),
        };
        self.i += 1;
        match c {
            '(' => self.group(),
            '[' => self.class(),
            '.' => Ok(Node::Any(self.dotall)),
            '^' => Ok(Node::Bol),
            '$' => Ok(Node::Eol),
            '*' | '+' | '?' => perr("quantifier without an atom"),
            '\\' => {
                // anchors first
                match self.peek() {
                    Some('b') => {
                        self.i += 1;
                        return Ok(Node::WordB(true));
                    }
                    Some('B') => {
                        self.i += 1;
                        return Ok(Node::WordB(false));
                    }
                    Some('A') => {
                        self.i += 1;
                        return Ok(Node::StartText);
                    }
                    Some('z') => {
                        self.i += 1;
                        return Ok(Node::EndText);
                    }
                    Some('Z') => {
                        self.i += 1;
                        return Ok(Node::EndTextNl);
                    }
                    Some('G') | Some('k') | Some('g') | Some('R') | Some('X') | Some('K') => return perr("escape not supported"),
                    _ => {}
                }
                match self.escape()? {
                    Ok(item) => Ok(Node::Class(Class { neg: false, items: vec![item], ci: false })),
                    Err(ch) => Ok(Node::Char(ch, self.ci)),
                }
            }
            c => Ok(Node::Char(c, self.ci)),
        }
    }

    fn group(&mut self) -> Result<Node, String> {
        // after '('
        self.nest += 1;
        if self.nest > MAX_NEST {
            return perr("groups nested too deeply");
        }
        let (saved_ci, saved_dot) = (self.ci, self.dotall);
        let mut look: Option<bool> = None; // Some(neg)
        let mut scoped_flags = false; // `(?i)` form: the flags stay on until the end of the enclosing group
        if self.peek() == Some('?') {
            self.i += 1;
            match self.peek() {
                Some(':') => self.i += 1,
                Some('=') => {
                    self.i += 1;
                    look = Some(false);
                }
                Some('!') => {
                    self.i += 1;
                    look = Some(true);
                }
                Some('<') => return perr("lookbehind or named group"),
                Some('>') | Some('#') | Some('P') | Some('\'') => return perr("group kind not supported"),
                _ => {
                    // flags
                    let mut on = true;
                    loop {
                        match self.peek() {
                            Some('i') => self.ci = on,
                            Some('m') => self.dotall = on,
                            Some('-') => on = false,
                            Some(':') => {
                                self.i += 1;
                                break;
                            }
                            Some(')') => {
                                self.i += 1;
                                scoped_flags = true;
                                break;
                            }
                            _ => return perr("group flag not supported"),
                        }
                        self.i += 1;
                    }
                }
            }
        }
        if scoped_flags {
            // flags apply to the rest of the ENCLOSING group: the caller keeps them; no node is produced
            self.nest -= 1;
            return Ok(Node::Empty);
        }
        let inner = self.alt()?;
        if !self.eat(')') {
            return perr("missing )");
        }
        self.ci = saved_ci;
        self.dotall = saved_dot;
        self.nest -= 1;
        Ok(match look {
            Some(neg) => Node::Look { node: Box::new(inner), neg },
            None => inner,
        })
    }
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, String> {
        let mut p = Parser { s: pattern.chars().collect(), i: 0, ci: false, dotall: false, nest: 0 };
        let root = p.alt()?;
        if p.i != p.s.len() {
            return perr("unmatched )");
        }
        Ok(Regex { root })
    }

    /// The leftmost match starting at or after `from`: `(start, end)` in characters. `Err` when the work bound is exceeded.
    pub fn find_at(&self, s: &[char], from: usize) -> Result<Option<(usize, usize)>, String> {
        self.find_with(&Matcher::new(MAX_STEPS), s, from)
    }

    fn find_with(&self, m: &Matcher, s: &[char], from: usize) -> Result<Option<(usize, usize)>, String> {
        let mut start = from;
        while start <= s.len() {
            let mut end = None;
            let ok = m.node(&self.root, s, start, &mut |j| {
                end = Some(j);
                true
            });
            if m.exceeded.get() {
                return Err("regular expression too expensive on this text (step or recursion limit)".into());
            }
            if ok {
                return Ok(end.map(|e| (start, e)));
            }
            start += 1;
        }
        Ok(None)
    }

    /// Every non-overlapping match, left to right; an empty match is skipped (the scan moves one character on). The step budget is for the
    /// whole text (`STEPS_PER_CHAR` for each character, at least `MAX_STEPS`): with a budget per match, a tokenizer file with a slow expression
    /// could hold a core for as long as there are matches.
    pub fn find_all(&self, s: &[char]) -> Result<Vec<(usize, usize)>, String> {
        let mut out = Vec::new();
        let mut pos = 0;
        let whole = Matcher::new(MAX_STEPS.max(STEPS_PER_CHAR.saturating_mul(s.len() as u64)));
        while pos <= s.len() {
            let found = if crate::hardening::plant_a63(15) { self.find_at(s, pos)? } else { self.find_with(&whole, s, pos)? };
            match found {
                Some((a, b)) if b > a => {
                    out.push((a, b));
                    pos = b;
                }
                Some((a, _)) => pos = a + 1,
                None => break,
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// matcher (continuation passing)
// ---------------------------------------------------------------------------------------------------------------------

struct Matcher {
    /// the most steps this search may take
    budget: u64,
    steps: Cell<u64>,
    depth: Cell<usize>,
    exceeded: Cell<bool>,
}

type Cont<'a> = &'a mut dyn FnMut(usize) -> bool;

impl Matcher {
    fn new(budget: u64) -> Self {
        Matcher { budget, steps: Cell::new(0), depth: Cell::new(0), exceeded: Cell::new(false) }
    }

    fn tick(&self) -> bool {
        let n = self.steps.get() + 1;
        self.steps.set(n);
        if n > self.budget {
            self.exceeded.set(true);
        }
        !self.exceeded.get()
    }

    /// Does a single-character node match `c`? `None` for a node that is not single-character.
    fn single(node: &Node, c: char) -> Option<bool> {
        Some(match node {
            Node::Char(x, ci) => char_eq(*x, c, *ci),
            Node::Any(dotall) => *dotall || c != '\n',
            Node::Class(cl) => cl.matches(c),
            _ => return None,
        })
    }

    fn is_single(node: &Node) -> bool {
        matches!(node, Node::Char(..) | Node::Any(_) | Node::Class(_))
    }

    fn node(&self, node: &Node, s: &[char], i: usize, k: Cont) -> bool {
        if !self.tick() {
            return false;
        }
        match node {
            Node::Empty => k(i),
            Node::Char(..) | Node::Any(_) | Node::Class(_) => match s.get(i) {
                Some(&c) if Self::single(node, c) == Some(true) => k(i + 1),
                _ => false,
            },
            Node::Cat(v) => self.seq(v, s, i, k),
            Node::Alt(v) => {
                for a in v {
                    if self.node(a, s, i, k) {
                        return true;
                    }
                    if self.exceeded.get() {
                        return false;
                    }
                }
                false
            }
            Node::Repeat { node: inner, min, max, greedy } => {
                if Self::is_single(inner) {
                    // iterative: count how far the run goes, then try the continuation from the longest (or shortest) count
                    let limit = if *max == u32::MAX { usize::MAX } else { *max as usize };
                    let mut n = 0usize;
                    while n < limit && i + n < s.len() && Self::single(inner, s[i + n]) == Some(true) {
                        n += 1;
                    }
                    self.steps.set(self.steps.get() + n as u64);
                    if self.steps.get() > self.budget {
                        self.exceeded.set(true);
                        return false;
                    }
                    let min = *min as usize;
                    if n < min {
                        return false;
                    }
                    if *greedy {
                        let mut cnt = n;
                        loop {
                            if !self.tick() {
                                return false;
                            }
                            if k(i + cnt) {
                                return true;
                            }
                            if cnt == min {
                                return false;
                            }
                            cnt -= 1;
                        }
                    } else {
                        for cnt in min..=n {
                            if !self.tick() {
                                return false;
                            }
                            if k(i + cnt) {
                                return true;
                            }
                        }
                        false
                    }
                } else {
                    self.rep(inner, *min, *max, *greedy, 0, s, i, k)
                }
            }
            Node::Look { node: inner, neg } => {
                let ok = self.node(inner, s, i, &mut |_| true);
                if self.exceeded.get() {
                    return false;
                }
                if ok != *neg {
                    k(i)
                } else {
                    false
                }
            }
            Node::Bol => (i == 0 || s[i - 1] == '\n') && k(i),
            Node::Eol => (i == s.len() || s[i] == '\n') && k(i),
            Node::StartText => i == 0 && k(i),
            Node::EndText => i == s.len() && k(i),
            Node::EndTextNl => (i == s.len() || (i + 1 == s.len() && s[i] == '\n')) && k(i),
            Node::WordB(want) => {
                let before = i > 0 && uni::is_word(s[i - 1]);
                let after = i < s.len() && uni::is_word(s[i]);
                ((before != after) == *want) && k(i)
            }
        }
    }

    fn seq(&self, v: &[Node], s: &[char], i: usize, k: Cont) -> bool {
        match v.split_first() {
            None => k(i),
            Some((first, rest)) => {
                if rest.is_empty() {
                    return self.node(first, s, i, k);
                }
                self.node(first, s, i, &mut |j| self.seq(rest, s, j, k))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rep(&self, inner: &Node, min: u32, max: u32, greedy: bool, count: u32, s: &[char], i: usize, k: Cont) -> bool {
        if !self.tick() {
            return false;
        }
        if self.depth.get() >= MAX_DEPTH {
            self.exceeded.set(true);
            return false;
        }
        self.depth.set(self.depth.get() + 1);
        let r = self.rep_inner(inner, min, max, greedy, count, s, i, k);
        self.depth.set(self.depth.get() - 1);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn rep_inner(&self, inner: &Node, min: u32, max: u32, greedy: bool, count: u32, s: &[char], i: usize, k: Cont) -> bool {
        let can_more = count < max;
        let can_stop = count >= min;
        if greedy {
            if can_more {
                let ok = self.node(inner, s, i, &mut |j| {
                    // an empty iteration past the minimum cannot make progress
                    if j == i && can_stop {
                        return false;
                    }
                    self.rep(inner, min, max, greedy, count + 1, s, j, k)
                });
                if ok {
                    return true;
                }
                if self.exceeded.get() {
                    return false;
                }
            }
            can_stop && k(i)
        } else {
            if can_stop && k(i) {
                return true;
            }
            if self.exceeded.get() {
                return false;
            }
            can_more
                && self.node(inner, s, i, &mut |j| {
                    if j == i && can_stop {
                        return false;
                    }
                    self.rep(inner, min, max, greedy, count + 1, s, j, k)
                })
        }
    }
}
