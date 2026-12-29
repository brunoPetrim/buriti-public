//! Constrained decoding, part 1 (D82): a byte-level grammar matcher (a pushdown automaton run as a set of stacks, in the
//! style of llama.cpp's grammar sampler) and the token mask built from it. `jsonschema.rs` turns a JSON Schema into a
//! `Grammar`; the engine asks `Constraint::mask` before sampling and `Constraint::accept` after.
//!
//! How it works:
//! - A grammar is a set of rules; a rule is a list of alternatives; an alternative is a sequence of symbols; a symbol is
//!   either a set of bytes or a reference to a rule. Matching is on BYTES (no code points): strings accept every byte
//!   above 0x1F except quote and backslash, so a UTF-8 sequence split across tokens is fine. The cost is that the matcher
//!   does not validate UTF-8 itself; it trusts the model (the engine's `Utf8Stream` still decodes the output).
//! - The state is a set of stacks. The top of a stack is the next terminal expected; an empty stack means "the grammar
//!   is complete here". Rules are expanded lazily: a rule reference is replaced by one stack per alternative, and when
//!   the reference is the last symbol of its alternative the continuation is dropped (tail call), so right-recursive
//!   repetition (`rep ::= x rep | ""`) keeps a constant stack depth. Left recursion is refused when the grammar is built
//!   (`Builder::build`); the step budget of an expansion stays as a last defence against a hang.
//! - The token mask walks a trie of the vocabulary's byte strings with the current stacks: a branch whose next byte no
//!   stack accepts is cut, so most of the 150k tokens are never looked at. The mask of a state is cached by the state.
//!   Special tokens are not in the trie (a token such as `<|im_end|>` must never be matched as text); the end-of-text
//!   tokens are allowed exactly when the grammar is complete.
//! - The masks are kept ACROSS requests (item 18): the cache lives in the trie, so it belongs to one vocabulary and goes away
//!   with the model; the key is the whole grammar (compared for equality, not by a hash) plus the state. It is a LRU with a
//!   byte cap (`MASK_CACHE_BYTES`). A request with the same schema as an earlier one does not walk the vocabulary again.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

/// A set of bytes (256 bits).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ByteSet([u64; 4]);

impl ByteSet {
    pub const fn empty() -> Self {
        ByteSet([0; 4])
    }
    pub fn single(b: u8) -> Self {
        let mut s = Self::empty();
        s.insert(b);
        s
    }
    pub fn range(lo: u8, hi: u8) -> Self {
        let mut s = Self::empty();
        for b in lo..=hi {
            s.insert(b);
        }
        s
    }
    pub fn of(bytes: &[u8]) -> Self {
        let mut s = Self::empty();
        for &b in bytes {
            s.insert(b);
        }
        s
    }
    pub fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    pub fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] >> (b & 63)) & 1 == 1
    }
    pub fn union(mut self, o: Self) -> Self {
        for i in 0..4 {
            self.0[i] |= o.0[i];
        }
        self
    }
    pub fn negate(mut self) -> Self {
        for i in 0..4 {
            self.0[i] = !self.0[i];
        }
        self
    }
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|w| *w == 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sym {
    Set(ByteSet),
    Rule(u32),
}

/// Grammar under construction. A rule is created first (so it can refer to itself) and its alternatives are added later.
#[derive(Default)]
pub struct Builder {
    rules: Vec<Vec<Vec<Sym>>>,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }
    /// A new, still empty rule.
    pub fn rule(&mut self) -> u32 {
        self.rules.push(Vec::new());
        (self.rules.len() - 1) as u32
    }
    /// Adds an alternative (a sequence of symbols; an empty sequence matches the empty string) to a rule.
    pub fn alt(&mut self, rule: u32, seq: Vec<Sym>) {
        self.rules[rule as usize].push(seq);
    }
    /// A rule with the given alternatives.
    pub fn rule_of(&mut self, alts: Vec<Vec<Sym>>) -> u32 {
        let r = self.rule();
        for a in alts {
            self.alt(r, a);
        }
        r
    }
    /// The literal text as a sequence of single-byte symbols.
    pub fn lit(s: &str) -> Vec<Sym> {
        s.bytes().map(|b| Sym::Set(ByteSet::single(b))).collect()
    }
    /// `seq?`
    pub fn opt(&mut self, seq: Vec<Sym>) -> u32 {
        self.rule_of(vec![seq, Vec::new()])
    }
    /// `(a | b | ...)*` as a right-recursive rule.
    pub fn star(&mut self, alts: Vec<Vec<Sym>>) -> u32 {
        let r = self.rule();
        for mut a in alts {
            a.push(Sym::Rule(r));
            self.alt(r, a);
        }
        self.alt(r, Vec::new());
        r
    }
    /// At most `n` repetitions of `seq` (nested optionals).
    pub fn up_to(&mut self, seq: Vec<Sym>, n: usize) -> u32 {
        let mut inner = self.rule_of(vec![Vec::new()]);
        for _ in 0..n {
            let mut s = seq.clone();
            s.push(Sym::Rule(inner));
            inner = self.rule_of(vec![s, Vec::new()]);
        }
        inner
    }
    /// A rule that can start with itself (directly or through other rules, skipping empty prefixes) would expand forever.
    fn reject_left_recursion(&self) -> Result<(), String> {
        let n = self.rules.len();
        let mut nullable = vec![false; n];
        loop {
            let mut changed = false;
            for r in 0..n {
                if !nullable[r] && self.rules[r].iter().any(|alt| alt.iter().all(|s| matches!(s, Sym::Rule(x) if nullable[*x as usize]))) {
                    nullable[r] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // edges: a rule to the rules that can come first in one of its alternatives
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (r, alts) in self.rules.iter().enumerate() {
            for alt in alts {
                for s in alt {
                    match s {
                        Sym::Set(_) => break,
                        Sym::Rule(x) => {
                            if (*x as usize) < n {
                                edges[r].push(*x as usize);
                                if !nullable[*x as usize] {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        // cycle search (colors: 0 new, 1 on the path, 2 done)
        fn visit(r: usize, edges: &[Vec<usize>], color: &mut [u8]) -> bool {
            color[r] = 1;
            for &x in &edges[r] {
                if color[x] == 1 || (color[x] == 0 && visit(x, edges, color)) {
                    return true;
                }
            }
            color[r] = 2;
            false
        }
        let mut color = vec![0u8; n];
        for r in 0..n {
            if color[r] == 0 && visit(r, &edges, &mut color) {
                return Err("grammar: left recursion is not supported (a rule can start with itself)".into());
            }
        }
        Ok(())
    }

    pub fn build(self, root: u32) -> Result<Grammar, String> {
        if root as usize >= self.rules.len() {
            return Err("grammar: the start rule does not exist".into());
        }
        self.reject_left_recursion()?;
        let mut alts: Vec<Vec<Sym>> = Vec::new();
        let mut rule_alts: Vec<Vec<u32>> = Vec::with_capacity(self.rules.len());
        for r in &self.rules {
            let mut ids = Vec::with_capacity(r.len());
            for a in r {
                for s in a {
                    if let Sym::Rule(x) = s {
                        if *x as usize >= self.rules.len() {
                            return Err("grammar: reference to a rule that does not exist".into());
                        }
                    }
                }
                ids.push(alts.len() as u32);
                alts.push(a.clone());
            }
            rule_alts.push(ids);
        }
        Ok(Grammar { alts, rule_alts, root })
    }
}

/// A position: (alternative, index of the next symbol in it). A stack keeps the continuation of every open rule; its top
/// (last element) is what comes next.
type Pos = (u32, u32);
pub type Stack = Vec<Pos>;

/// Steps allowed for one expansion before the grammar is declared too ambiguous (or left-recursive).
const EXPAND_BUDGET: usize = 20_000;

#[derive(PartialEq, Eq)]
pub struct Grammar {
    alts: Vec<Vec<Sym>>,
    rule_alts: Vec<Vec<u32>>,
    root: u32,
}

impl Grammar {
    /// Expands `start` until every stack has a terminal (or nothing) on top; pushes the results to `out`.
    fn expand(&self, start: Stack, out: &mut Vec<Stack>) {
        let mut budget = EXPAND_BUDGET;
        let mut work = vec![start];
        while let Some(mut st) = work.pop() {
            if budget == 0 {
                out.clear();
                return;
            }
            budget -= 1;
            loop {
                match st.last().copied() {
                    None => {
                        out.push(st);
                        break;
                    }
                    Some((a, i)) => {
                        let alt = &self.alts[a as usize];
                        if i as usize >= alt.len() {
                            st.pop();
                            continue;
                        }
                        match alt[i as usize] {
                            Sym::Set(_) => {
                                out.push(st);
                                break;
                            }
                            Sym::Rule(r) => {
                                if i as usize + 1 >= alt.len() {
                                    st.pop(); // tail call: nothing to come back to
                                } else if let Some(top) = st.last_mut() {
                                    top.1 = i + 1;
                                }
                                for &ra in &self.rule_alts[r as usize] {
                                    let mut ns = st.clone();
                                    ns.push((ra, 0));
                                    work.push(ns);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    fn finish(mut stacks: Vec<Stack>) -> Vec<Stack> {
        stacks.sort();
        stacks.dedup();
        stacks
    }

    /// The state before any byte.
    pub fn start(&self) -> Vec<Stack> {
        let mut out = Vec::new();
        for &a in &self.rule_alts[self.root as usize] {
            self.expand(vec![(a, 0)], &mut out);
        }
        Self::finish(out)
    }

    /// The state after the byte `b`; empty when no stack accepts it.
    pub fn step(&self, stacks: &[Stack], b: u8) -> Vec<Stack> {
        let mut out = Vec::new();
        for st in stacks {
            if let Some(&(a, i)) = st.last() {
                if let Sym::Set(s) = self.alts[a as usize][i as usize] {
                    if s.contains(b) {
                        let mut ns = st.clone();
                        if let Some(top) = ns.last_mut() {
                            top.1 = i + 1;
                        }
                        self.expand(ns, &mut out);
                    }
                }
            }
        }
        Self::finish(out)
    }

    /// The bytes some stack accepts next.
    pub fn allowed(&self, stacks: &[Stack]) -> ByteSet {
        let mut set = ByteSet::empty();
        for st in stacks {
            if let Some(&(a, i)) = st.last() {
                if let Sym::Set(s) = self.alts[a as usize][i as usize] {
                    set = set.union(s);
                }
            }
        }
        set
    }

    /// Can the text end here?
    pub fn is_complete(stacks: &[Stack]) -> bool {
        stacks.iter().any(|s| s.is_empty())
    }

    /// Whole-string match (tests and validation of finished output).
    pub fn matches(&self, text: &[u8]) -> bool {
        let mut st = self.start();
        for &b in text {
            st = self.step(&st, b);
            if st.is_empty() {
                return false;
            }
        }
        Self::is_complete(&st)
    }
}

/// A trie of the byte strings of the vocabulary.
pub struct TokenTrie {
    nodes: Vec<TrieNode>,
    pub n_vocab: usize,
    /// masks of earlier requests of this vocabulary (item 18)
    masks: Mutex<MaskCache>,
}

/// Memory cap of the mask cache of one loaded model (a mask of a 150k vocabulary is about 19 KB).
const MASK_CACHE_BYTES: usize = 16 << 20;
/// Different grammars remembered at the same time.
const MASK_CACHE_GRAMMARS: usize = 32;

/// Planted bugs of the tests (`BURITI_PLANT_A26_JSON=<n>`): 1 another grammar's id is reused, 2 one cache for every
/// vocabulary, 3 the state is left out of the key, 4 the cap is not enforced.
#[cfg(test)]
fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A26_JSON").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
fn plant() -> u32 {
    0
}

struct Slot {
    bits: Arc<Vec<u64>>,
    used: u64,
    size: usize,
}

/// LRU of token masks: grammar id -> state -> mask.
struct MaskCache {
    /// (id, grammar, last use); ids are never reused
    grammars: Vec<(u64, Arc<Grammar>, u64)>,
    masks: HashMap<u64, HashMap<Vec<Stack>, Slot>>,
    /// last use -> entry, oldest first
    order: BTreeMap<u64, (u64, Vec<Stack>)>,
    next_id: u64,
    tick: u64,
    bytes: usize,
    limit: usize,
    #[cfg(test)]
    hits: u64,
}

impl MaskCache {
    fn new(limit: usize) -> Self {
        MaskCache {
            grammars: Vec::new(),
            masks: HashMap::new(),
            order: BTreeMap::new(),
            next_id: 0,
            tick: 0,
            bytes: 0,
            limit,
            #[cfg(test)]
            hits: 0,
        }
    }

    /// The id of this grammar: the one of an equal grammar seen before, or a new one.
    fn register(&mut self, g: &Arc<Grammar>) -> u64 {
        self.tick += 1;
        let tick = self.tick;
        let bug = plant() == 1;
        if let Some(e) = self.grammars.iter_mut().find(|e| bug || e.1 == *g) {
            e.2 = tick;
            return e.0;
        }
        if self.grammars.len() >= MASK_CACHE_GRAMMARS {
            if let Some(at) = (0..self.grammars.len()).min_by_key(|&i| self.grammars[i].2) {
                let (old, _, _) = self.grammars.swap_remove(at);
                self.forget(old);
            }
        }
        self.next_id += 1;
        self.grammars.push((self.next_id, g.clone(), tick));
        self.next_id
    }

    fn forget(&mut self, id: u64) {
        let Some(states) = self.masks.remove(&id) else { return };
        for slot in states.into_values() {
            self.order.remove(&slot.used);
            self.bytes -= slot.size;
        }
    }

    fn get(&mut self, id: u64, stacks: &[Stack]) -> Option<Arc<Vec<u64>>> {
        let key: &[Stack] = if plant() == 3 { &[] } else { stacks };
        self.tick += 1;
        let slot = self.masks.get_mut(&id)?.get_mut(key)?;
        if let Some(k) = self.order.remove(&slot.used) {
            self.order.insert(self.tick, k);
        }
        slot.used = self.tick;
        #[cfg(test)]
        {
            self.hits += 1;
        }
        Some(slot.bits.clone())
    }

    fn insert(&mut self, id: u64, stacks: &[Stack], bits: Arc<Vec<u64>>) {
        let key: Vec<Stack> = if plant() == 3 { Vec::new() } else { stacks.to_vec() };
        // the key is stored twice (map and order)
        let size = bits.len() * 8 + 2 * key.iter().map(|s| s.len() * std::mem::size_of::<Pos>() + std::mem::size_of::<Stack>()).sum::<usize>() + 128;
        if size > self.limit {
            return;
        }
        self.tick += 1;
        let used = self.tick;
        if let Some(old) = self.masks.entry(id).or_default().insert(key.clone(), Slot { bits, used, size }) {
            self.order.remove(&old.used); // two requests computed the same mask at the same time
            self.bytes -= old.size;
        }
        self.order.insert(used, (id, key));
        self.bytes += size;
        while self.bytes > self.limit && plant() != 4 {
            let Some((_, (g, k))) = self.order.pop_first() else { break };
            if let Some(states) = self.masks.get_mut(&g) {
                if let Some(slot) = states.remove(&k) {
                    self.bytes -= slot.size;
                }
                if states.is_empty() {
                    self.masks.remove(&g);
                }
            }
        }
    }
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

impl TokenTrie {
    /// `bytes_of(id)` gives the text bytes of a token, or `None` for tokens that must never be produced as text (special
    /// and control tokens, which includes the end-of-text tokens: `Constraint` handles those on its own).
    pub fn build(n_vocab: usize, bytes_of: impl Fn(u32) -> Option<Vec<u8>>) -> TokenTrie {
        let mut nodes = vec![TrieNode::default()];
        for id in 0..n_vocab as u32 {
            let Some(bytes) = bytes_of(id) else { continue };
            if bytes.is_empty() {
                continue;
            }
            let mut at = 0usize;
            for &b in &bytes {
                let next = match nodes[at].children.iter().find(|(c, _)| *c == b) {
                    Some(&(_, n)) => n as usize,
                    None => {
                        nodes.push(TrieNode::default());
                        let n = nodes.len() - 1;
                        nodes[at].children.push((b, n as u32));
                        n
                    }
                };
                at = next;
            }
            nodes[at].tokens.push(id);
        }
        TokenTrie { nodes, n_vocab, masks: Mutex::new(MaskCache::new(MASK_CACHE_BYTES)) }
    }

    fn mask_cache(&self) -> MutexGuard<'_, MaskCache> {
        #[cfg(test)]
        if plant() == 2 {
            static SHARED: std::sync::OnceLock<Mutex<MaskCache>> = std::sync::OnceLock::new();
            return SHARED.get_or_init(|| Mutex::new(MaskCache::new(MASK_CACHE_BYTES))).lock().unwrap_or_else(|e| e.into_inner());
        }
        self.masks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Tests: the cap of the cache; 0 turns it off.
    #[cfg(test)]
    pub(crate) fn set_mask_cache_limit(&self, bytes: usize) {
        let mut c = self.mask_cache();
        *c = MaskCache::new(bytes);
    }

    /// Tests: (masks kept, bytes counted, lookups that found a mask).
    #[cfg(test)]
    pub(crate) fn mask_cache_stats(&self) -> (usize, usize, u64) {
        let c = self.mask_cache();
        (c.order.len(), c.bytes, c.hits)
    }

    /// The set of token ids (as a bitset) whose bytes keep the grammar alive from `stacks`.
    ///
    /// The walk interns every distinct grammar state and remembers the transition (state, byte) -> state, so the grammar step runs
    /// once per distinct pair and not once per trie node: inside a string, for instance, almost every byte leads back to the same
    /// state, and the 150k nodes of the vocabulary cost a hash lookup each instead of a stack copy and an expansion.
    fn allowed_bits(&self, g: &Grammar, stacks: &[Stack]) -> Vec<u64> {
        const DEAD: u32 = u32::MAX;
        let mut bits = vec![0u64; self.n_vocab.div_ceil(64)];
        let mut ids: HashMap<Vec<Stack>, u32> = HashMap::new();
        let mut states: Vec<Vec<Stack>> = Vec::new();
        let mut allowed: Vec<ByteSet> = Vec::new();
        let mut trans: HashMap<(u32, u8), u32> = HashMap::new();
        let intern = |st: Vec<Stack>, ids: &mut HashMap<Vec<Stack>, u32>, states: &mut Vec<Vec<Stack>>, allowed: &mut Vec<ByteSet>| -> u32 {
            if let Some(&i) = ids.get(&st) {
                return i;
            }
            let i = states.len() as u32;
            allowed.push(g.allowed(&st));
            ids.insert(st.clone(), i);
            states.push(st);
            i
        };
        let start = intern(stacks.to_vec(), &mut ids, &mut states, &mut allowed);
        let mut work: Vec<(usize, u32)> = vec![(0, start)];
        while let Some((node, s)) = work.pop() {
            for &(b, child) in &self.nodes[node].children {
                if !allowed[s as usize].contains(b) {
                    continue;
                }
                let next = match trans.get(&(s, b)) {
                    Some(&n) => n,
                    None => {
                        let ns = g.step(&states[s as usize], b);
                        let n = if ns.is_empty() { DEAD } else { intern(ns, &mut ids, &mut states, &mut allowed) };
                        trans.insert((s, b), n);
                        n
                    }
                };
                if next == DEAD {
                    continue;
                }
                for &tk in &self.nodes[child as usize].tokens {
                    bits[(tk >> 6) as usize] |= 1u64 << (tk & 63);
                }
                if !self.nodes[child as usize].children.is_empty() {
                    work.push((child as usize, next));
                }
            }
        }
        bits
    }
}

/// What the grammar forces next (ROADMAP 133).
#[path = "grammar_forced.rs"]
pub(crate) mod forced_text;

/// The constraint of one request: the grammar state; the masks are cached in the trie.
pub struct Constraint {
    grammar: Arc<Grammar>,
    trie: Arc<TokenTrie>,
    stacks: Vec<Stack>,
    eos: Vec<u32>,
    /// id of `grammar` in the mask cache of `trie`
    id: u64,
    /// how the answer lays out its white space (`forced_text`)
    style: forced_text::Style,
}

impl Constraint {
    pub fn new(grammar: Arc<Grammar>, trie: Arc<TokenTrie>, eos: Vec<u32>) -> Result<Constraint, String> {
        let stacks = grammar.start();
        if stacks.is_empty() {
            return Err("grammar: it accepts no text (or it is too ambiguous)".into());
        }
        let id = trie.mask_cache().register(&grammar);
        Ok(Constraint { grammar, trie, stacks, eos, id, style: Default::default() })
    }

    pub fn is_complete(&self) -> bool {
        Grammar::is_complete(&self.stacks)
    }

    /// Sets the logit of every token the grammar forbids to -infinity. Returns false when no token is allowed at all (a
    /// dead end: the caller should stop).
    pub fn mask(&mut self, logits: &mut [f32]) -> bool {
        // the lock is not held while the vocabulary is walked
        let cached = self.trie.mask_cache().get(self.id, &self.stacks);
        let bits = match cached {
            Some(b) => b,
            None => {
                let b = Arc::new(self.trie.allowed_bits(&self.grammar, &self.stacks));
                self.trie.mask_cache().insert(self.id, &self.stacks, b.clone());
                b
            }
        };
        let complete = self.is_complete();
        let mut any = false;
        for (i, l) in logits.iter_mut().enumerate() {
            let ok = i < self.trie.n_vocab && (bits[i >> 6] >> (i & 63)) & 1 == 1 || (complete && self.eos.contains(&(i as u32)));
            if ok {
                any = true;
            } else {
                *l = f32::NEG_INFINITY;
            }
        }
        any
    }

    /// Advances over the bytes of an accepted token. Returns false (and keeps the state) if the grammar rejects them.
    pub fn accept(&mut self, token_bytes: &[u8]) -> bool {
        let mut st = self.stacks.clone();
        let mut allowed = Vec::with_capacity(token_bytes.len());
        for &b in token_bytes {
            allowed.push(self.grammar.allowed(&st));
            st = self.grammar.step(&st, b);
            if st.is_empty() {
                return false;
            }
        }
        for (&b, a) in token_bytes.iter().zip(&allowed) {
            self.style.saw(b, a);
        }
        self.stacks = st;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn abc_grammar() -> Grammar {
        // root ::= "a" ("b" | "c")* "d"
        let mut b = Builder::new();
        let root = b.rule();
        let tail = b.star(vec![Builder::lit("b"), Builder::lit("c")]);
        let mut seq = Builder::lit("a");
        seq.push(Sym::Rule(tail));
        seq.extend(Builder::lit("d"));
        b.alt(root, seq);
        b.build(root).unwrap()
    }

    #[test]
    fn matches_the_language_and_nothing_else() {
        let g = abc_grammar();
        for ok in ["ad", "abd", "acbcd", "abbbbbbd"] {
            assert!(g.matches(ok.as_bytes()), "{ok} must match");
        }
        for bad in ["", "a", "abx", "abdd", "bd", "ada", "abcdc"] {
            assert!(!g.matches(bad.as_bytes()), "{bad} must not match");
        }
    }

    #[test]
    fn repetition_keeps_the_stack_depth_constant() {
        let g = abc_grammar();
        let mut st = g.start();
        st = g.step(&st, b'a');
        let depth0 = st.iter().map(|s| s.len()).max().unwrap();
        for _ in 0..5000 {
            st = g.step(&st, b'b');
        }
        assert_eq!(st.iter().map(|s| s.len()).max().unwrap(), depth0, "right recursion must not grow the stack");
        assert!(st.len() <= 4);
    }

    #[test]
    fn left_recursion_is_refused_when_the_grammar_is_built() {
        // r ::= r "a" | "a"
        let mut b = Builder::new();
        let r = b.rule();
        let mut s = vec![Sym::Rule(r)];
        s.extend(Builder::lit("a"));
        b.alt(r, s);
        b.alt(r, Builder::lit("a"));
        let e = b.build(r).err().expect("must be refused");
        assert!(e.contains("left recursion"), "{e}");
        // through another rule, and through an empty prefix: a ::= b "x"; b ::= "" | a
        let mut b = Builder::new();
        let (a, c) = (b.rule(), b.rule());
        b.alt(a, vec![Sym::Rule(c), Sym::Set(ByteSet::single(b'x'))]);
        b.alt(c, Vec::new());
        b.alt(c, vec![Sym::Rule(a)]);
        assert!(b.build(a).is_err());
        // right recursion is fine, and so is a rule that merely refers to another before a terminal
        assert!(abc_grammar().matches(b"abcd"));
    }

    #[test]
    fn a_schema_that_refers_to_itself_without_progress_is_refused() {
        // the expansion budget is still there as a last defence, but this is caught before: {"$ref":"#"} is r ::= r
        let mut b = Builder::new();
        let r = b.rule();
        b.alt(r, vec![Sym::Rule(r)]);
        assert!(b.build(r).is_err());
    }

    #[test]
    fn byte_sets() {
        let s = ByteSet::range(b'0', b'9');
        assert!(s.contains(b'5') && !s.contains(b'a'));
        let n = ByteSet::of(b"\"\\").negate();
        assert!(!n.contains(b'"') && !n.contains(b'\\') && n.contains(b'x') && n.contains(0xC3));
        assert!(ByteSet::empty().is_empty() && !s.is_empty());
    }

    /// A toy vocabulary: single bytes plus a few multi-byte tokens and one special token.
    fn toy_trie() -> (TokenTrie, Vec<Vec<u8>>) {
        let toks: Vec<Vec<u8>> = vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec(), b"d".to_vec(), b"ab".to_vec(), b"bcd".to_vec(), b"abd".to_vec(), b"dd".to_vec(), b"x".to_vec(), b"<eos>".to_vec()];
        let t2 = toks.clone();
        let trie = TokenTrie::build(toks.len(), move |id| if id == 9 { None } else { Some(t2[id as usize].clone()) });
        (trie, toks)
    }

    #[test]
    fn token_mask_follows_the_grammar() {
        let (trie, toks) = toy_trie();
        let mut c = Constraint::new(Arc::new(abc_grammar()), Arc::new(trie), vec![9]).unwrap();
        let allowed = |c: &mut Constraint| -> Vec<usize> {
            let mut l = vec![0.0f32; 10];
            assert!(c.mask(&mut l));
            (0..10).filter(|i| l[*i].is_finite()).collect()
        };
        // at the start only "a" and the tokens that begin with "a" (and stay valid) can come: a, ab, abd
        assert_eq!(allowed(&mut c), vec![0, 4, 6]);
        assert!(c.accept(&toks[0]));
        // after "a": b, c, d, bcd (valid), and not "dd" (past the end) nor "x" nor the end-of-text token (incomplete)
        assert_eq!(allowed(&mut c), vec![1, 2, 3, 5]);
        assert!(!c.accept(b"x"), "a rejected token must not change the state");
        assert!(c.accept(&toks[5]));
        assert!(c.is_complete());
        // complete: only the end-of-text token is left
        assert_eq!(allowed(&mut c), vec![9]);
    }

    #[test]
    fn mask_cache_is_reused_for_the_same_state() {
        let (trie, _) = toy_trie();
        let mut c = Constraint::new(Arc::new(abc_grammar()), Arc::new(trie), vec![9]).unwrap();
        assert!(c.accept(b"a"));
        let mut l = vec![0.0f32; 10];
        c.mask(&mut l);
        let n = c.trie.mask_cache_stats().0;
        assert!(c.accept(b"b"));
        let mut l2 = vec![0.0f32; 10];
        c.mask(&mut l2);
        assert_eq!(c.trie.mask_cache_stats().0, n, "after a b the state is the same: no new mask");
        assert_eq!(l.iter().map(|x| x.is_finite()).collect::<Vec<_>>(), l2.iter().map(|x| x.is_finite()).collect::<Vec<_>>());
    }

    // ---- masks kept across requests (item 18)

    /// All single bytes (in the order given by `flip`), a few longer tokens, and one end-of-text id after them.
    fn byte_trie(flip: bool) -> Arc<TokenTrie> {
        let long: [&[u8]; 6] = [b"{\"", b"\":", b"12", b"true", b"\"}", b"xy"];
        Arc::new(TokenTrie::build(256 + long.len() + 1, move |id| match id as usize {
            i if i < 256 => Some(vec![if flip { 255 - i as u8 } else { i as u8 }]),
            i if i < 256 + 6 => Some(long[i - 256].to_vec()),
            _ => None,
        }))
    }
    const EOS: u32 = 262;

    fn schema(v: serde_json::Value) -> Arc<Grammar> {
        Arc::new(crate::jsonschema::grammar_for_schema(&v).unwrap())
    }

    /// Feeds `text` byte by byte; every mask must equal the one computed without any cache.
    fn check(trie: &Arc<TokenTrie>, g: &Arc<Grammar>, text: &[u8]) {
        let mut c = Constraint::new(g.clone(), trie.clone(), vec![EOS]).unwrap();
        for at in 0..=text.len() {
            let want = trie.allowed_bits(g, &c.stacks);
            let complete = c.is_complete();
            let mut l = vec![0.0f32; trie.n_vocab];
            c.mask(&mut l);
            for (i, x) in l.iter().enumerate() {
                let ok = (want[i >> 6] >> (i & 63)) & 1 == 1 || (complete && i as u32 == EOS);
                assert_eq!(x.is_finite(), ok, "token {i} after {at} bytes of {:?}", String::from_utf8_lossy(text));
            }
            if at < text.len() {
                assert!(c.accept(&text[at..at + 1]), "byte {at} of {:?}", String::from_utf8_lossy(text));
            }
        }
    }

    fn literal(s: &str) -> Arc<Grammar> {
        let mut b = Builder::new();
        let r = b.rule();
        b.alt(r, Builder::lit(s));
        Arc::new(b.build(r).unwrap())
    }

    #[test]
    fn another_grammar_never_gets_a_stale_mask() {
        // the two grammars have the same stacks and different bytes
        let trie = byte_trie(false);
        check(&trie, &literal("a1"), b"a1");
        check(&trie, &literal("b2"), b"b2");
        check(&trie, &literal("a1"), b"a1");
        let a = schema(serde_json::json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}));
        let b = schema(serde_json::json!({"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"]}));
        for _ in 0..2 {
            check(&trie, &a, b"{\"a\":12}");
            check(&trie, &b, b"{\"b\":true}");
        }
    }

    #[test]
    fn another_vocabulary_never_gets_a_stale_mask() {
        let (one, two) = (byte_trie(false), byte_trie(true));
        let g = literal("q7");
        check(&one, &g, b"q7");
        check(&two, &g, b"q7");
    }

    #[test]
    fn the_same_schema_reuses_the_masks_of_an_earlier_request() {
        let trie = byte_trie(false);
        let v = serde_json::json!({"type":"object","properties":{"a":{"type":"integer"},"s":{"type":"string"}},"required":["a","s"]});
        let text = b"{\"a\":12,\"s\":\"xy\"}";
        check(&trie, &schema(v.clone()), text);
        let (masks, bytes, hits) = trie.mask_cache_stats();
        assert!(masks > 0 && bytes > 0);
        check(&trie, &schema(v), text); // built again from the schema: an equal grammar
        let (masks2, _, hits2) = trie.mask_cache_stats();
        assert_eq!(masks2, masks, "no new mask for the same schema");
        assert!(hits2 >= hits + text.len() as u64, "{hits2} {hits}");
    }

    #[test]
    fn the_cache_respects_its_memory_cap_and_off_changes_nothing() {
        let trie = byte_trie(false);
        let g = schema(serde_json::json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}));
        for limit in [0usize, 1500] {
            trie.set_mask_cache_limit(limit);
            check(&trie, &g, b"{\"a\":12}");
            check(&trie, &g, b"{\"a\":12}");
            let (masks, bytes, _) = trie.mask_cache_stats();
            assert!(bytes <= limit, "{bytes} > {limit}");
            assert!(limit > 0 || masks == 0);
        }
    }

    #[test]
    fn the_least_recently_used_mask_leaves_first() {
        let bits = Arc::new(vec![1u64; 8]);
        let (a, b, c): (Vec<Stack>, Vec<Stack>, Vec<Stack>) = (vec![vec![(0, 0)]], vec![vec![(0, 1)]], vec![vec![(0, 2)]]);
        let mut probe = MaskCache::new(usize::MAX);
        probe.insert(1, &a, bits.clone());
        let mut m = MaskCache::new(2 * probe.bytes);
        m.insert(1, &a, bits.clone());
        m.insert(1, &b, bits.clone());
        assert!(m.get(1, &a).is_some());
        m.insert(1, &c, bits);
        assert!(m.get(1, &b).is_none(), "b was used longest ago");
        assert!(m.get(1, &a).is_some() && m.get(1, &c).is_some());
    }

    #[test]
    fn the_number_of_grammars_is_bounded() {
        let mut m = MaskCache::new(usize::MAX);
        for i in 0..MASK_CACHE_GRAMMARS + 8 {
            let g = literal(&format!("g{i}"));
            let id = m.register(&g);
            m.insert(id, &g.start(), Arc::new(vec![0u64; 1]));
        }
        assert_eq!(m.grammars.len(), MASK_CACHE_GRAMMARS);
        assert_eq!(m.order.len(), MASK_CACHE_GRAMMARS, "the masks of a forgotten grammar go with it");
    }
}
