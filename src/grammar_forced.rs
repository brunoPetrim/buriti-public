//! The text a grammar forces (ROADMAP 133): after the opening quote of a member name, for instance, only the rest of the name can follow.
//!
//! `Constraint::forced_text` walks the grammar from the current state while one single byte is possible and returns those bytes. They are
//! only ever used as a DRAFT (`native/forced_draft.rs`): the model still computes every row and the usual sampling decides each token, so the answer
//! is the one it would have written anyway. Accepting them blindly was the other design: the text of the forced part would be the same, but
//! the model often has several ways to cut the same bytes into tokens, and another cut changes the KV cache and with it what follows.
//!
//! Being a draft, it may also GUESS: JSON lets white space stand between any two marks, so strictly almost nothing is forced beyond the names.
//! Where the choice is "white space or one given byte", the white space the answer used the last time after the same mark is assumed
//! (`Style`). A wrong guess costs time, never a different answer.

use super::{ByteSet, Constraint, Grammar, TokenTrie};

/// Planted bugs of the tests (`BURITI_PLANT_A70_FORCED=<n>`, read once): 1 no white space is ever guessed, 2 a grammar that may go on counts as
/// finished, 3 a draft keeps tokens the grammar refuses, 4 every token counts as writable, 5 the text goes on after the grammar is complete,
/// 6 the finished grammar ends the answer before the token limit does, 7 tokens that do not spell the text are kept, 8 the text inside strings
/// teaches the white space.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_FORCED").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
pub(crate) fn plant(_: u32) -> bool {
    false
}

const WS: [u8; 4] = [b' ', b'\n', b'\r', b'\t'];

impl ByteSet {
    fn count(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }

    /// The byte of a set that holds exactly one.
    fn only(&self) -> Option<u8> {
        if self.count() != 1 {
            return None;
        }
        self.0.iter().position(|w| *w != 0).map(|i| (i as u32 * 64 + self.0[i].trailing_zeros()) as u8)
    }

    fn without_ws(mut self) -> Self {
        for b in WS {
            self.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
        }
        self
    }
}

/// Above this many possible bytes the state is free text (the inside of a string), where white space says nothing about the layout.
const STRUCTURAL: u32 = 64;

/// The white space the answer puts after each mark (`:`, `,`, `{`...), learnt from what was written so far.
#[derive(Default)]
pub(super) struct Style {
    after: Vec<(u8, Vec<u8>)>,
    /// the last byte that was not optional white space, and the optional white space written since
    prev: Option<u8>,
    gap: Vec<u8>,
}

impl Style {
    /// Before anything was seen: one space after `:` and `,`, as most models write JSON.
    fn get(&self, mark: Option<u8>) -> &[u8] {
        let Some(m) = mark else { return b"" };
        match self.after.iter().find(|(b, _)| *b == m) {
            _ if plant(1) => b"",
            Some((_, w)) => w.as_slice(),
            None if m == b':' || m == b',' => b" ",
            None => b"",
        }
    }

    fn learn(&mut self, mark: u8, gap: &[u8]) {
        match self.after.iter_mut().find(|(b, _)| *b == mark) {
            Some(e) => e.1 = gap.to_vec(),
            None => self.after.push((mark, gap.to_vec())),
        }
    }

    /// The answer wrote `b` where `allowed` was possible.
    pub(super) fn saw(&mut self, b: u8, allowed: &ByteSet) {
        let n = allowed.count();
        let layout = n <= STRUCTURAL || plant(8);
        if layout && n > 1 && WS.contains(&b) {
            self.gap.push(b);
            return;
        }
        if layout && n > 1 || !self.gap.is_empty() {
            if let Some(p) = self.prev {
                let gap = std::mem::take(&mut self.gap);
                self.learn(p, &gap);
                // one member per line: the next members will be on their own lines too
                if p == b'{' && gap.first() == Some(&b'\n') && !self.after.iter().any(|(m, _)| *m == b',') {
                    self.learn(b',', &gap);
                }
            }
        }
        self.gap.clear();
        self.prev = Some(b);
    }
}

impl TokenTrie {
    /// Can the grammar write the token `id`, whose text is `bytes`?
    fn holds(&self, bytes: &[u8], id: u32) -> bool {
        let mut at = 0usize;
        for b in bytes {
            match self.nodes[at].children.iter().find(|(c, _)| c == b) {
                Some(&(_, n)) => at = n as usize,
                None => return plant(4),
            }
        }
        self.nodes[at].tokens.contains(&id) || plant(4)
    }
}

impl Constraint {
    /// The text is complete and nothing can follow it: only the end of the answer is left.
    pub(crate) fn finished(&self) -> bool {
        self.is_complete() && (plant(2) || self.grammar.allowed(&self.stacks).is_empty())
    }

    pub(crate) fn holds(&self, bytes: &[u8], id: u32) -> bool {
        self.trie.holds(bytes, id)
    }

    /// The bytes that must come next, at most `max`; empty at a real choice. With `guess` it also goes on over optional white space (see the
    /// header). The state does not change.
    pub(crate) fn forced_text(&self, guess: bool, max: usize) -> Vec<u8> {
        let g = &self.grammar;
        let mut st = self.stacks.clone();
        let (mut prev, mut gap) = (self.style.prev, self.style.gap.clone());
        let mut out = Vec::new();
        while out.len() < max && (!Grammar::is_complete(&st) || plant(5)) {
            let allowed = g.allowed(&st);
            let b = match (allowed.only(), allowed.without_ws().only()) {
                (Some(b), _) => b,
                (None, Some(b)) if guess => {
                    // the rest of the expected white space, when what is already written is its beginning
                    let rest = self.style.get(prev).strip_prefix(gap.as_slice()).unwrap_or_default();
                    for &w in rest {
                        let next = g.step(&st, w);
                        if next.is_empty() {
                            break;
                        }
                        st = next;
                        out.push(w);
                    }
                    b
                }
                _ => break,
            };
            let next = g.step(&st, b);
            if next.is_empty() {
                break;
            }
            st = next;
            out.push(b);
            prev = Some(b);
            gap.clear();
        }
        out
    }

    /// Cuts a draft before its first token the grammar refuses (the text so far or a draft model know nothing about the grammar).
    pub(crate) fn keep_valid(&self, draft: &mut Vec<u32>, bytes_of: impl Fn(u32) -> Vec<u8>) {
        if plant(3) {
            return;
        }
        let mut st = self.stacks.clone();
        let mut ok = |t: u32| {
            let bytes = bytes_of(t);
            if bytes.is_empty() || !self.trie.holds(&bytes, t) {
                return false;
            }
            for b in bytes {
                st = self.grammar.step(&st, b);
                if st.is_empty() {
                    return false;
                }
            }
            true
        };
        let n = draft.iter().take_while(|t| ok(**t)).count();
        draft.truncate(n);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Builder, Sym};
    use super::*;
    use serde_json::{json, Value};
    use std::sync::Arc;

    /// Ids 0 to 255 are the single bytes; then a few longer tokens; the last id is a control token.
    const LONG: [&[u8]; 4] = [b"name", b"\":", b" \"", b"<tool_call>"];
    const CONTROL: u32 = 260;

    fn text_of(id: u32) -> Vec<u8> {
        match id {
            0..=255 => vec![id as u8],
            256..=259 => LONG[id as usize - 256].to_vec(),
            _ => b"<|im_end|>".to_vec(),
        }
    }

    fn start(g: Grammar) -> Constraint {
        let trie = TokenTrie::build(261, |id| (id != CONTROL).then(|| text_of(id)));
        Constraint::new(Arc::new(g), Arc::new(trie), vec![CONTROL]).unwrap()
    }

    fn after(schema: &Value, written: &str) -> Constraint {
        let mut c = start(crate::jsonschema::grammar_for_schema(schema).unwrap());
        assert!(c.accept(written.as_bytes()), "{written}");
        c
    }

    fn forced(schema: &Value, written: &str, guess: bool) -> String {
        String::from_utf8(after(schema, written).forced_text(guess, 256)).unwrap()
    }

    /// The names are in alphabetical order, the order in which `serde_json` keeps the members of an object.
    fn person() -> Value {
        json!({"type": "object", "properties": {"name": {"type": "string"}, "size": {"type": "integer"}, "town": {"type": "string"}}, "required": ["name", "size", "town"]})
    }

    #[test]
    fn a70_forced_strict_text_stops_at_every_choice() {
        let s = person();
        assert_eq!(forced(&s, "", false), "{");
        assert_eq!(forced(&s, "{", false), "", "white space or the quote");
        assert_eq!(forced(&s, "{\"", false), "name\"");
        assert_eq!(forced(&s, "{\"na", false), "me\"", "from the middle of a name");
        assert_eq!(forced(&s, "{\"name\": \"An", false), "", "inside a string everything is possible");
        assert_eq!(forced(&s, "{\"name\": \"Ana\", \"size\": 3", true), "", "a number may go on");
        let e = json!({"enum": ["red", "rust"]});
        assert_eq!(forced(&e, "", false), "\"r");
        assert_eq!(forced(&e, "\"re", false), "d\"", "and then the value is complete: white space or the end");
        assert_eq!(after(&s, "{\"").forced_text(true, 3), b"nam", "the limit");
    }

    #[test]
    fn a70_forced_guess_follows_the_layout_of_the_answer() {
        let s = person();
        // nothing seen yet: a space after the colon
        // the value of `size` is a number: its first digit is a choice, so the guess stops at the colon
        assert_eq!(forced(&s, "", true), "{\"name\": \"");
        assert_eq!(forced(&s, "{\"name\": \"Ana\"", true), ", \"size\":");
        assert_eq!(forced(&s, "{\"name\": \"Ana\",", true), " \"size\":");
        assert_eq!(forced(&s, "{\"name\": \"Ana\", ", true), "\"size\":", "the space is already there");
        // compact: the colon had no space after it
        assert_eq!(forced(&s, "{\"name\":\"Ana\",\"size\":3,", true), "\"town\":\"");
        // one member per line, with its indent; also when the line break was already written
        assert_eq!(forced(&s, "{\n  \"name\": \"Ana\",", true), "\n  \"size\":");
        assert_eq!(forced(&s, "{\n  \"name\": \"Ana\",\n", true), "  \"size\":");
        assert_eq!(forced(&s, "{\n  \"name\": \"Ana\",\n  \"size\": 3,", true), "\n  \"town\": \"");
        // the text of a string teaches nothing: `x,y:z` is not the layout
        assert_eq!(forced(&s, "{\"name\": \"x,y:z\",", true), " \"size\":");
        assert_eq!(forced(&s, "{\"name\": \"a,   b\",", true), " \"size\":");
    }

    #[test]
    fn a70_forced_text_never_goes_past_a_complete_answer() {
        // "a", or "ab": after the "a" the only possible byte is "b", but the answer may also end there
        let mut b = Builder::new();
        let tail = b.opt(Builder::lit("b"));
        let mut seq = Builder::lit("a");
        seq.push(Sym::Rule(tail));
        let r = b.rule_of(vec![seq]);
        let mut c = start(b.build(r).unwrap());
        assert_eq!(c.forced_text(true, 9), b"a");
        assert!(!c.finished());
        assert!(c.accept(b"a"));
        assert!(c.is_complete() && !c.finished(), "it may still go on");
        assert!(c.forced_text(true, 9).is_empty());
        assert!(c.accept(b"b"));
        assert!(c.finished());
    }

    #[test]
    fn a70_forced_tool_call_is_mostly_forced() {
        let params = json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
        let shape = crate::jsonschema::CallShape { before: "<tool_call>\n{\"name\": ", middle: ", \"arguments\": ", after: "}\n</tool_call>", separator: "\n", max_calls: 1 };
        let g = || crate::jsonschema::grammar_for_calls(&[("get_weather", &params)], &shape).unwrap();
        let mut c = start(g());
        assert_eq!(String::from_utf8(c.forced_text(false, 256)).unwrap(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {");
        assert_eq!(String::from_utf8(c.forced_text(true, 256)).unwrap(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"");
        assert!(c.accept(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\""));
        assert_eq!(String::from_utf8(c.forced_text(true, 256)).unwrap(), "}}\n</tool_call>");
        assert!(!c.finished() && c.accept(b"}}\n</tool_call>") && c.finished());
    }

    #[test]
    fn a70_forced_draft_is_cut_where_the_grammar_refuses_it() {
        let c = after(&person(), "{\"");
        let cut = |d: &[u32]| {
            let mut d = d.to_vec();
            c.keep_valid(&mut d, text_of);
            d
        };
        assert_eq!(cut(&[256, 257, 258, b'x' as u32]), [256, 257, 258, b'x' as u32], "name, quote and colon, space and quote, text");
        assert_eq!(cut(&[256, 257, b'7' as u32]), [256, 257], "the value is a string");
        assert!(cut(&[b'q' as u32, 256]).is_empty());
        // a control token never belongs to the text, even where any text is allowed
        let c = after(&person(), "{\"name\": \"");
        let mut d = vec![b'A' as u32, CONTROL, b'b' as u32];
        c.keep_valid(&mut d, text_of);
        assert_eq!(d, [b'A' as u32]);
    }

    #[test]
    fn a70_forced_only_tokens_of_the_trie_are_writable() {
        let c = after(&person(), "{");
        assert!(c.holds(b"name", 256) && c.holds(b"n", b'n' as u32) && c.holds(b"<tool_call>", 259));
        assert!(!c.holds(b"name", 257), "another token");
        assert!(!c.holds(b"<|im_end|>", CONTROL) && !c.holds(b"names", 256));
    }
}
