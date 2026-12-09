// Helpers of the manual validate-cli workflow (m31, D222 draft): the SCENARIOS of the line editor, a faithful JavaScript port of the
// decoder and the editor of src/cli/lineedit.rs that proves the expectations of every scenario, and the section `cli` of the CI report.
//
//   node tools/ci-cli.js write    write tools/ci-cli-scenarios.json (what tools/ci-cli-pty.py sends and expects; the .py has no key tables of its own)
//   node tools/ci-cli.js check    exit 1 if that file is not what `write` would write, or if a scenario disagrees with the port
//
// Why this exists: the pseudo-terminal driver (tools/ci-cli-pty.py) cannot run on the development machine (Windows has no `pty`), so the
// part that CAN be proven here is proven here: the bytes of each key, and what the editor must show and store for them, are computed twice
// (the declared expectation written by hand below, and the port) and the test fails when they differ. The port is a copy of the Rust code,
// not the Rust code: the Rust unit tests (src/cli/tests_m27.rs, src/cli/tests_m32.rs) remain the proof of the editor itself.
// The CTRLC sessions (m32, D222) hold the Ctrl+C rules of the prompt: text dropped, hint on an empty line, second one in a row leaves (130).
// Only reads and writes files of this repository; nothing is executed.
"use strict";
const fs = require("fs");
const path = require("path");
const { digestSection } = require("./ci-network.js");

const PROMPT = "buriti> ";
const KEY_PLACEHOLDER = "{API_KEY}";
const MAX_ENTRIES = 500;
const MAX_LEN = 4096;

// ---------------------------------------------------------------------------------------------------- the keys
const NAMED = {
  Left: "\x1b[D", Right: "\x1b[C", Up: "\x1b[A", Down: "\x1b[B", Home: "\x1b[H", End: "\x1b[F", Delete: "\x1b[3~", Backspace: "\x7f", Enter: "\r",
  "C-a": "\x01", "C-e": "\x05", "C-u": "\x15", "C-k": "\x0b", "C-w": "\x17", "C-c": "\x03", "C-d": "\x04",
  // other encodings of the same keys that terminals send (xterm "application mode" and the VT220 ones)
  Home1: "\x1b[1~", End4: "\x1b[4~", UpSS3: "\x1bOA", DownSS3: "\x1bOB", Bksp08: "\x08",
};

// one token = one write to the terminal. "t:<text>" typed text, "paste:<text>" ONE write that may hold several lines, "raw:<hex>" raw bytes.
function tokenBytes(tok) {
  if (Object.prototype.hasOwnProperty.call(NAMED, tok)) return Buffer.from(NAMED[tok], "latin1");
  if (tok.startsWith("t:")) return Buffer.from(tok.slice(2), "utf8");
  if (tok.startsWith("paste:")) return Buffer.from(tok.slice(6), "utf8");
  if (tok.startsWith("raw:")) {
    if (!/^([0-9a-f]{2})+$/.test(tok.slice(4))) throw new Error("bad raw token " + tok);
    return Buffer.from(tok.slice(4), "hex");
  }
  throw new Error("unknown key token: " + tok);
}

// ---------------------------------------------------------------------------------------------------- port of the decoder
class Decoder {
  constructor() { this.pend = []; this.lastCr = false; }
  feed(bytes) {
    this.pend.push(...bytes);
    const out = [];
    let i = 0;
    const p = this.pend;
    while (i < p.length) {
      const b = p[i];
      const rest = p.slice(i);
      let key = null, used = 1;
      if (b === 0x1b) {
        if (rest.length < 2) break;
        if (rest[1] === 0x5b) {
          let end = -1;
          for (let j = 2; j < rest.length; j++) if (rest[j] >= 0x40 && rest[j] <= 0x7e) { end = j; break; }
          if (end < 0) {
            if (rest.length > 32) { this.pend = []; return out; }
            break;
          }
          const params = Buffer.from(rest.slice(2, end)).toString("latin1");
          const first = params.split(";")[0];
          const fin = String.fromCharCode(rest[end]);
          let k = { A: "Up", B: "Down", C: "Right", D: "Left", H: "Home", F: "End" }[fin];
          if (fin === "~") k = { 1: "Home", 7: "Home", 4: "End", 8: "End", 3: "Delete" }[first] || "Other";
          if (!k) k = "Other";
          if (params.includes(";") && fin !== "~") k = "Other";
          key = { k }; used = end + 1;
        } else if (rest[1] === 0x4f) {
          if (rest.length < 3) break;
          key = { k: { A: "Up", B: "Down", C: "Right", D: "Left", H: "Home", F: "End" }[String.fromCharCode(rest[2])] || "Other" }; used = 3;
        } else { key = { k: "Other" }; used = 1; }
      } else if (b === 0x0d) key = { k: "Enter" };
      else if (b === 0x0a) key = this.lastCr ? null : { k: "Enter" };
      else if (b === 0x7f || b === 0x08) key = { k: "Backspace" };
      else if (b === 0x03) key = { k: "Interrupt" };
      else if (b === 0x04) key = { k: "Eof" };
      else if (b === 0x01) key = { k: "Home" };
      else if (b === 0x05) key = { k: "End" };
      else if (b === 0x02) key = { k: "Left" };
      else if (b === 0x06) key = { k: "Right" };
      else if (b === 0x10) key = { k: "Up" };
      else if (b === 0x0e) key = { k: "Down" };
      else if (b === 0x15) key = { k: "KillToStart" };
      else if (b === 0x0b) key = { k: "KillToEnd" };
      else if (b === 0x17) key = { k: "KillWord" };
      else if (b <= 0x1f) key = { k: "Other" };
      else if (b <= 0x7e) key = { k: "Char", c: String.fromCharCode(b) };
      else {
        const need = b >= 0xc2 && b <= 0xdf ? 2 : b >= 0xe0 && b <= 0xef ? 3 : b >= 0xf0 && b <= 0xf4 ? 4 : 0;
        if (need === 0) key = { k: "Other" };
        else if (rest.length < need) break;
        else {
          const s = Buffer.from(rest.slice(0, need)).toString("utf8");
          key = s.includes("�") ? { k: "Other" } : { k: "Char", c: [...s][0] };
          if (key.k === "Other") used = 1; else used = need;
        }
      }
      this.lastCr = b === 0x0d;
      i += used;
      if (key) out.push(key);
    }
    this.pend = p.slice(i);
    return out;
  }
}

// ---------------------------------------------------------------------------------------------------- port of the editor
class Editor {
  constructor(hist) { this.buf = []; this.cur = 0; this.hist = hist; this.pos = hist.length; this.draft = []; }
  text() { return this.buf.join(""); }
  set(s) { this.buf = [...s]; this.cur = this.buf.length; }
  // Ctrl+C on a line with text (port of Editor::discard): the buffer, the cursor and the history position go back to the start
  discard() { this.buf = []; this.cur = 0; this.pos = this.hist.length; this.draft = []; }
  deleteForward() { if (this.cur >= this.buf.length) return "Nothing"; this.buf.splice(this.cur, 1); return "Redraw"; }
  apply(key) {
    switch (key.k) {
      case "Char": this.buf.splice(this.cur, 0, key.c); this.cur++; return "Redraw";
      case "Other": return "Nothing";
      case "Enter": return "Submit";
      case "Backspace": if (this.cur === 0) return "Nothing"; this.cur--; this.buf.splice(this.cur, 1); return "Redraw";
      case "Delete": return this.deleteForward();
      case "Eof": return this.buf.length === 0 ? "Eof" : this.deleteForward();
      case "Left": if (this.cur === 0) return "Nothing"; this.cur--; return "Redraw";
      case "Right": if (this.cur >= this.buf.length) return "Nothing"; this.cur++; return "Redraw";
      case "Home": this.cur = 0; return "Redraw";
      case "End": this.cur = this.buf.length; return "Redraw";
      case "KillToStart": this.buf.splice(0, this.cur); this.cur = 0; return "Redraw";
      case "KillToEnd": this.buf.length = this.cur; return "Redraw";
      case "KillWord": {
        let s = this.cur;
        while (s > 0 && this.buf[s - 1] === " ") s--;
        while (s > 0 && this.buf[s - 1] !== " ") s--;
        this.buf.splice(s, this.cur - s); this.cur = s; return "Redraw";
      }
      case "Up":
        if (this.pos === 0) return "Nothing";
        if (this.pos === this.hist.length) this.draft = this.buf.slice();
        this.pos--; this.set(this.hist[this.pos]); return "Redraw";
      case "Down":
        if (this.pos >= this.hist.length) return "Nothing";
        this.pos++; this.set(this.pos === this.hist.length ? this.draft.join("") : this.hist[this.pos]); return "Redraw";
      case "Interrupt": return "Interrupt";
      default: throw new Error("key " + key.k);
    }
  }
}

// may this line be written to the history file? (port of lineedit::storable)
function storable(line, secret) {
  if (!line.trim() || line.startsWith(" ") || [...line].length > MAX_LEN || /[\n\r]/.test(line)) return false;
  if (secret && secret.length >= 8 && line.includes(secret)) return false;
  const lower = line.toLowerCase();
  const words = lower.split(/\s+/).filter(Boolean);
  if (words[0] === "key" || lower.includes("bearer ")) return false;
  if (words[0] === "config" && words[1] === "set" && ["key", "token", "pass", "secret", "proxy", "@"].some((w) => lower.includes(w))) return false;
  return true;
}

// the history file after `line` is remembered (port of lineedit::remember: no duplicate of the last line, at most MAX_ENTRIES)
function remember(hist, line, secret) {
  if (!storable(line, secret)) return hist;
  if (hist.length && hist[hist.length - 1] === line) return hist;
  const all = hist.concat([line]);
  return all.slice(Math.max(0, all.length - MAX_ENTRIES));
}

// Runs the tokens of one step against an editor. Returns { screen: {text, cursor}, submitted: [lines] } and keeps the state in `st`
// ({ dec, ed }). `hist` is the history the prompt shows (it grows with every submitted line).
function runTokens(st, tokens, hist, secret, replace) {
  const submitted = [];
  for (const tok of tokens) {
    let bytes = tokenBytes(tok);
    if (replace) bytes = Buffer.from(bytes.toString("latin1").split(KEY_PLACEHOLDER).join(replace), "latin1");
    // one write: feed the whole token (the decoder keeps unfinished sequences for the next token, as the program does)
    for (const key of st.dec.feed([...bytes])) {
      if (st.ended) break; // the program has left: what comes after is never read
      // port of run_edit: any key except Ctrl+C disarms the "second Ctrl+C in a row"
      if (key.k !== "Interrupt") st.armed = false;
      const act = st.ed.apply(key);
      if (act === "Submit") {
        const line = st.ed.text();
        submitted.push(line);
        hist = remember(hist, line, secret);
        st.ed = new Editor(hist.slice());
      } else if (act === "Eof") {
        st.ended = "Eof";
      } else if (act === "Interrupt") {
        if (st.ed.buf.length) { st.ed.discard(); st.armed = false; } // text: dropped, no hint, nothing is submitted or stored
        else if (st.armed) st.ended = "Quit"; // second one in a row on an empty line: the program leaves (status 130)
        else { st.hints = (st.hints || 0) + 1; st.armed = true; } // empty line: the hint, a fresh prompt
      }
    }
  }
  return { submitted, hist, screen: { text: st.ed.text(), cursor: st.ed.cur } };
}

// ---------------------------------------------------------------------------------------------------- the scenarios
// steps: [{ tokens, screen? }]  screen = what the terminal must show (after the prompt) once the tokens are in: text and the cursor column
// inside the text. `enter` (default true): the harness sends Enter after the last step. `stored`: the lines the history file gains.
// `submits`: how many prompts to wait for when the tokens themselves hold the Enters (a paste). `output_contains`: printable text that
// must appear in what the program printed for the submitted line.
const S = (text, cursor) => ({ text, cursor: cursor === undefined ? [...text].length : cursor });
const SCENARIOS = [
  { id: "typing", what: "typed text appears and is stored on Enter", steps: [{ tokens: ["t:e1 hello"], screen: S("e1 hello") }], stored: ["e1 hello"] },
  { id: "left-bksp-del-right", what: "Left, Left, Backspace, Delete, Right then typing edits in the middle", steps: [{ tokens: ["t:e2 abcd", "Left", "Left", "Backspace", "Delete", "Right", "t:X"], screen: S("e2 adX") }], stored: ["e2 adX"] },
  { id: "home-end", what: "Home and End (ESC [ H and ESC [ F)", steps: [{ tokens: ["t:e3 mid", "Home", "t:A", "End", "t:Z"], screen: S("Ae3 midZ") }], stored: ["Ae3 midZ"] },
  { id: "ctrl-a-e", what: "Ctrl+A and Ctrl+E", steps: [{ tokens: ["t:e4 x", "C-a", "t:B", "C-e", "t:Y"], screen: S("Be4 xY") }], stored: ["Be4 xY"] },
  { id: "ctrl-u", what: "Ctrl+U kills from the cursor to the start", steps: [{ tokens: ["t:e5 one two", "Left", "Left", "Left", "C-u"], screen: S("two", 0) }, { tokens: ["t:e5 "], screen: S("e5 two", 3) }], stored: ["e5 two"] },
  { id: "ctrl-k", what: "Ctrl+K kills from the cursor to the end", steps: [{ tokens: ["t:e6 keep gone", "Left", "Left", "Left", "Left", "Left", "C-k"], screen: S("e6 keep") }], stored: ["e6 keep"] },
  { id: "ctrl-w", what: "Ctrl+W kills the word before the cursor (twice, then typing)", steps: [{ tokens: ["t:e7 aa bb cc", "C-w"], screen: S("e7 aa bb ") }, { tokens: ["C-w"], screen: S("e7 aa ") }, { tokens: ["t:z"], screen: S("e7 aa z") }], stored: ["e7 aa z"] },
  { id: "alt-encodings", what: "Home as ESC [ 1 ~ and End as ESC [ 4 ~ (VT220 encodings)", steps: [{ tokens: ["t:e8 abc", "Home1", "t:<", "End4", "t:>"], screen: S("<e8 abc>") }], stored: ["<e8 abc>"] },
  { id: "ctrl-d-delete", what: "Ctrl+D on a line that is not empty deletes the character under the cursor (it does not exit)", steps: [{ tokens: ["t:e9 ab", "Left", "C-d"], screen: S("e9 a") }], stored: ["e9 a"] },
  { id: "ctrl-right-ignored", what: "Ctrl+Right (ESC [ 1 ; 5 C) is not an arrow of the editor: it is ignored, the cursor does not move", steps: [{ tokens: ["t:e10 ab", "Left", "raw:1b5b313b3543", "t:X"], screen: S("e10 aXb", 6) }], stored: ["e10 aXb"] },
  { id: "utf8-split", what: "a UTF-8 character sent in two writes (C3 then A7) arrives as one character", steps: [{ tokens: ["t:e11 a", "raw:c3", "raw:a7", "t:o"], screen: S("e11 aço") }], stored: ["e11 aço"] },
  { id: "history-draft", what: "Up twice, Down twice walks the history and brings the typed draft back", steps: [
    { tokens: ["t:e12 draft"], screen: S("e12 draft") }, { tokens: ["Up"], screen: S("e11 aço") }, { tokens: ["Up"], screen: S("e10 aXb") },
    { tokens: ["Down"], screen: S("e11 aço") }, { tokens: ["Down"], screen: S("e12 draft") }], stored: ["e12 draft"] },
  { id: "history-recall", what: "Up (as ESC O A) and Up recall older lines; Enter runs the recalled line again", steps: [{ tokens: ["UpSS3"], screen: S("e12 draft") }, { tokens: ["Up"], screen: S("e11 aço") }], stored: ["e11 aço"] },
  { id: "history-edit", what: "a recalled line can be edited before it is run", steps: [{ tokens: ["Up", "t:!"], screen: S("e11 aço!") }], stored: ["e11 aço!"] },
  { id: "paste-2-lines", what: "a paste of two lines in ONE write runs both lines, in order", enter: false, submits: 2, steps: [{ tokens: ["paste:e15 a\re15 b\r"] }], stored: ["e15 a", "e15 b"] },
  { id: "paste-4-lines-crlf", what: "a paste of four lines (CR LF, LF and CR LF endings, more than 64 bytes: the reader fills its buffer more than once) runs the four lines, no empty line in between", enter: false, submits: 4, steps: [{
    tokens: ["paste:e16 one\r\ne16 two\ne16 three 0123456789 0123456789 0123456789\r\ne16 four 0123456789 0123456789 0123456789 0123456789\r\n"] }],
    stored: ["e16 one", "e16 two", "e16 three 0123456789 0123456789 0123456789", "e16 four 0123456789 0123456789 0123456789 0123456789"] },
  { id: "space-not-stored", what: "a line that starts with a space is run but not stored", steps: [{ tokens: ["t: e17 hidden"], screen: S(" e17 hidden") }], stored: [] },
  { id: "api-key-not-stored", what: "a line that contains the API key is run but never stored (the key is replaced at run time and never printed in the log)", steps: [{ tokens: ["t:e18 " + KEY_PLACEHOLDER] }], stored: [] },
  { id: "bearer-not-stored", what: "a line with a bearer token is not stored", steps: [{ tokens: ["t:e19 Bearer abc123def456"], screen: S("e19 Bearer abc123def456") }], stored: [] },
  { id: "config-secret-not-stored", what: "`config set <something secret>` is not stored (the setting does not exist: nothing is changed)", steps: [{ tokens: ["t:config set secret_probe zz"], screen: S("config set secret_probe zz") }], stored: [] },
  { id: "dup-first", what: "a line is stored", steps: [{ tokens: ["t:e23 same"], screen: S("e23 same") }], stored: ["e23 same"] },
  { id: "dup-second", what: "the same line again right after is not stored twice", steps: [{ tokens: ["t:e23 same"], screen: S("e23 same") }], stored: [] },
  { id: "history-command", what: "the `history` command lists what was stored (the printed text is checked) and is stored itself", steps: [{ tokens: ["t:history"], screen: S("history") }], stored: ["history"], output_contains: ["e1 hello", "e2 adX", "History is on."] },
];

// ---------------------------------------------------------------------------------------------------- Ctrl+C sessions (D222, m32)
// Each one is a fresh `buriti --cli` session. steps: tokens sent in order; `screen` = the prompt row after them; `hints` = how many
// times the hint line has been printed since the session started (cumulative); `ends` = the program leaves after this step (status 130).
// A session without `ends` must still be alive at the end and leave with Ctrl+D (status 0). Nothing is ever stored by these sessions.
const EXIT_HINT = "(press Ctrl+C again, or Ctrl+D, to exit)";
const QUIT_STATUS = 130;
const CTRLC = [
  { id: "ctrl-c-draft", what: "Ctrl+C on a partly typed line shows ^C, drops the line, shows a fresh prompt, prints no hint, and the process lives",
    steps: [{ tokens: ["t:e24 partial"], screen: S("e24 partial"), hints: 0 }, { tokens: ["C-c"], screen: S(""), hints: 0, shows_c: true }] },
  { id: "ctrl-c-empty", what: "Ctrl+C on an empty line prints the hint once, shows a fresh prompt, and the process lives",
    steps: [{ tokens: ["C-c"], screen: S(""), hints: 1, shows_c: true }] },
  { id: "ctrl-c-twice", what: "a second Ctrl+C in a row on an empty line leaves with status 130 (the hint was printed once)",
    steps: [{ tokens: ["C-c"], hints: 1 }, { tokens: ["C-c"], hints: 1, ends: true }] },
  { id: "ctrl-c-key-between", what: "Ctrl+C, a key, Backspace, Ctrl+C are two separate empty-line hints: the process lives",
    steps: [{ tokens: ["C-c"], hints: 1 }, { tokens: ["t:x"], screen: S("x"), hints: 1 }, { tokens: ["Backspace"], screen: S(""), hints: 1 }, { tokens: ["C-c"], screen: S(""), hints: 2 }] },
  { id: "ctrl-c-line-between", what: "Ctrl+C, Enter on the empty line, Ctrl+C are two separate hints: the process lives",
    steps: [{ tokens: ["C-c"], hints: 1 }, { tokens: ["Enter"], screen: S(""), hints: 1 }, { tokens: ["C-c"], screen: S(""), hints: 2 }] },
  { id: "ctrl-c-draft-then-twice", what: "text, Ctrl+C (dropped), Ctrl+C (hint), Ctrl+C (leaves with status 130): the dropped line does not count",
    steps: [{ tokens: ["t:abc", "C-c"], screen: S(""), hints: 0 }, { tokens: ["C-c"], hints: 1 }, { tokens: ["C-c"], hints: 1, ends: true }] },
];

// ---------------------------------------------------------------------------------------------------- the file for the Python driver
function buildScenarioFile(secretDummy) {
  void secretDummy;
  const ctrl_c = CTRLC.map((s) => ({
    id: s.id, what: s.what,
    steps: s.steps.map((st) => ({
      tokens: st.tokens, send: st.tokens.map((t) => tokenBytes(t).toString("hex")),
      screen: st.screen ? { text: st.screen.text, cursor: st.screen.cursor } : null,
      hints: st.hints, ends: !!st.ends, shows_c: !!st.shows_c,
    })),
  }));
  const scenarios = SCENARIOS.map((s) => ({
    id: s.id, what: s.what, enter: s.enter !== false, submits: s.submits || 1, stored: s.stored, output_contains: s.output_contains || [],
    steps: s.steps.map((st) => ({
      tokens: st.tokens,
      send: st.tokens.map((t) => tokenBytes(t).toString("hex")),
      screen: st.screen ? { text: st.screen.text, cursor: st.screen.cursor } : null,
    })),
  }));
  return { schema: "buriti-cli-scenarios/1", prompt: PROMPT, key_placeholder: KEY_PLACEHOLDER, max_entries: MAX_ENTRIES, exit_hint: EXIT_HINT, quit_status: QUIT_STATUS, scenarios, ctrl_c };
}

// Runs the Ctrl+C sessions through the port and returns the disagreements with the declared expectations.
function verifyCtrlC(file) {
  const problems = [];
  for (const sc of file.ctrl_c) {
    const st = { dec: new Decoder(), ed: new Editor([]), armed: false, hints: 0, ended: null };
    let hist = [];
    let left = false;
    sc.steps.forEach((step, i) => {
      for (let k = 0; k < step.tokens.length; k++) if (!tokenBytes(step.tokens[k]).equals(Buffer.from(step.send[k], "hex"))) problems.push(`${sc.id}: step ${i} token ${step.tokens[k]}: hex differs from the key table`);
      const r = runTokens(st, step.tokens, hist, null, null);
      hist = r.hist;
      if (r.hist.length) problems.push(`${sc.id}: step ${i}: the port stored ${JSON.stringify(r.hist)} (a Ctrl+C session never stores anything)`);
      if (step.screen && !st.ended && (r.screen.text !== step.screen.text || r.screen.cursor !== step.screen.cursor)) problems.push(`${sc.id}: step ${i}: the port shows ${JSON.stringify(r.screen)} but the scenario expects ${JSON.stringify(step.screen)}`);
      if (st.hints !== step.hints) problems.push(`${sc.id}: step ${i}: the port printed the hint ${st.hints} time(s) but the scenario expects ${step.hints}`);
      if (step.ends !== (st.ended === "Quit")) problems.push(`${sc.id}: step ${i}: the port ${st.ended === "Quit" ? "left" : "did not leave"} but the scenario expects ends=${step.ends}`);
      if (st.ended === "Quit") left = true;
      else if (st.ended) problems.push(`${sc.id}: step ${i}: the editor ended with ${st.ended}`);
    });
    const last = sc.steps[sc.steps.length - 1];
    if (left && !last.ends) problems.push(`${sc.id}: the port left before the last step`);
  }
  return problems;
}

// Runs every scenario through the port and returns the list of disagreements with the declared expectations.
function verifyScenarios(file) {
  const problems = [];
  let hist = [];
  const secret = "buriti-" + "0123456789abcdef".repeat(4);
  for (const sc of file.scenarios) {
    const st = { dec: new Decoder(), ed: new Editor(hist.slice()) };
    const before = hist.slice();
    let last = null;
    sc.steps.forEach((step, i) => {
      const bytes = step.send.map((h) => Buffer.from(h, "hex"));
      const toks = step.tokens;
      for (let k = 0; k < toks.length; k++) if (!tokenBytes(toks[k]).equals(bytes[k])) problems.push(`${sc.id}: step ${i} token ${toks[k]}: hex differs from the key table`);
      const r = runTokens(st, toks, hist, secret, secret);
      hist = r.hist; last = r;
      if (step.screen && st.ed && !(r.submitted.length) && (r.screen.text !== step.screen.text || r.screen.cursor !== step.screen.cursor)) {
        problems.push(`${sc.id}: step ${i}: the port shows ${JSON.stringify(r.screen)} but the scenario expects ${JSON.stringify(step.screen)}`);
      }
      if (st.ended) problems.push(`${sc.id}: step ${i}: the editor ended (${st.ended}); end-of-session keys belong to their own sessions`);
    });
    let subs = [];
    if (sc.enter) {
      const r = runTokens(st, ["Enter"], hist, secret, secret);
      hist = r.hist; subs = r.submitted;
      if (subs.length !== 1) problems.push(`${sc.id}: Enter submitted ${subs.length} lines`);
    } else {
      subs = last.submitted;
      if (subs.length !== sc.submits) problems.push(`${sc.id}: the paste submitted ${subs.length} lines, the scenario waits for ${sc.submits}`);
      if (subs.some((l) => l === "")) problems.push(`${sc.id}: the paste submitted an empty line (a CR LF must be ONE Enter)`);
    }
    // what the file gained
    const added = hist.length - before.length;
    const got = added >= 0 ? hist.slice(hist.length - added) : [];
    if (JSON.stringify(got) !== JSON.stringify(sc.stored)) problems.push(`${sc.id}: the port stores ${JSON.stringify(got)} but the scenario expects ${JSON.stringify(sc.stored)}`);
  }
  return problems;
}

// ---------------------------------------------------------------------------------------------------- the CI report section
const cut = (s, n) => { const t = String(s == null ? "" : s); return t.length > n ? t.slice(0, n - 3) + "..." : t; };
const readOpt = (dir, name) => { try { return fs.readFileSync(path.join(dir, name), "utf8"); } catch (_) { return null; } };

const NOTE = "Only the manual validate-cli workflow fills this: the RELEASE executable on 127.0.0.1 with temporary folders, one tiny catalog model pulled through the CLI (SHA-256 checked by the program and again by the script), the interactive CLI driven through a pseudo-terminal that the script owns (Python standard library). What is sent, what the terminal showed and what was expected are in the step details. A model answer is checked only for 'not empty and not an error', never for its wording; timings are one run on a shared runner (NOISE).";

const NOT_COVERED = [
  "A real Windows console, Windows Terminal, PowerShell, cmd.exe and ConPTY: there is no interactive console on the runner and the Windows console mode code (GetConsoleMode/SetConsoleMode) was not exercised here (this workflow has no Windows job on purpose, it does not fake one).",
  "Real terminal emulators (Terminal.app, iTerm2, GNOME Terminal, xterm, tmux, ssh): the script plays a terminal that sends the byte sequences these terminals are documented to send; what a given emulator really sends for a key was not captured. Bracketed paste (ESC [ 200 ~) and Alt/Ctrl+arrow word jumps are not implemented by the editor and are not tested beyond 'Ctrl+Right is ignored'.",
  "CJK and other double-width characters, combining characters, right-to-left text and lines wider than the terminal (the editor does not handle them: it repaints one row; known limits in the code).",
  "Speed: no typing or answer speed is measured (one run on a shared runner is not a claim); a long chat, a big model, the llama.cpp engine, vision, audio, `run`, `quantize`, `transcribe`, `search` and `pull` of folders are not part of this workflow.",
  "Ctrl+C: at the prompt the sessions check ^C, the dropped line, the hint, the process staying alive, nothing stored, and status 130 after the second Ctrl+C; Ctrl+C during a model answer (it stops the answer, D222) needs a model that is still generating when the key is sent and is not driven by this workflow; Ctrl+C during a download or a load is not tested, nor is the real Windows console (Ctrl+C arrives as a key there only after the code clears the processed-input flag).",
  "Two terminals on one data folder at the same time, a history file edited by hand, and a history file on a read-only disk are not tested.",
];

function readCli(dir, phases = {}) {
  const text = readOpt(dir, "cli.json");
  const ph = phases.cli_validate ? { status: phases.cli_validate.exit_code === 0 ? "ok" : "failed", exit_code: phases.cli_validate.exit_code, seconds: phases.cli_validate.seconds } : { status: "not run" };
  const out = { status: text != null ? "measured" : phases.cli_validate || phases.build_release ? "no result file" : "not run", note: NOTE, phase: ph, not_covered: NOT_COVERED };
  if (text == null) return out;
  let j;
  try { j = JSON.parse(text); } catch (_) { return { ...out, status: "unreadable" }; }
  if (!j || j.schema !== "buriti-cli/1") return { ...out, status: "unreadable (schema " + cut(j && j.schema, 40) + ")" };
  out.platform = j.platform; out.arch = j.arch; out.python = j.python; out.binary = j.binary || null; out.summary = j.summary || null;
  out.sections = Object.entries(j.sections || {}).map(([k, v]) => digestSection(k, v));
  out.findings = out.sections.flatMap((s) => s.steps.filter((x) => x.result === "FAIL").map((x) => ({ section: s.name, step: x.name, detail: x.detail })));
  out.model = j.model || null;
  out.notes = (j.notes || []).slice(0, 10).map((n) => cut(n, 300));
  return out;
}

function renderMd(L, f) {
  if (!f || f.status === "not run") return;
  L.push("## The CLI and its line editor through a pseudo-terminal (validate-cli; timings are NOISE)");
  L.push("- phase: " + f.phase.status + (f.phase.seconds !== undefined ? ", " + f.phase.seconds + " s" : "") + "; " + (f.status === "measured" ? `${f.platform}/${f.arch}, python ${f.python}` : f.status));
  if (f.status === "measured") {
    if (f.summary) L.push("- steps: " + f.summary.passed + " passed, " + f.summary.failed + " FAILED, " + f.summary.skipped + " skipped or not run");
    if (f.model) L.push("- model: " + cut(JSON.stringify(f.model), 300));
    for (const s of f.sections) {
      L.push("");
      L.push(`### ${s.name}: ${s.what} (${s.passed} pass, ${s.failed} FAIL, ${s.skipped} skipped)`);
      for (const x of s.steps) L.push(`- ${x.result}: ${x.name}${x.detail ? " -- " + x.detail : ""}`);
      if (Object.keys(s.facts).length) L.push("- facts: " + cut(JSON.stringify(s.facts), 900));
    }
    if (f.findings.length) {
      L.push("");
      L.push("**Failed steps (a difference between what the code promises and what the program did, or a lab problem; read the detail):**");
      for (const x of f.findings) L.push(`- ${x.section}: ${x.step} -- ${x.detail || ""}`);
    }
    for (const x of f.notes) L.push("- note: " + x);
  }
  L.push("");
  L.push("Not covered by this workflow:");
  for (const x of f.not_covered) L.push("- " + x);
  L.push("");
}

const FILE = path.join(__dirname, "ci-cli-scenarios.json");
const render = () => JSON.stringify(buildScenarioFile(), null, 1) + "\n";

if (require.main === module) {
  const cmd = process.argv[2];
  if (cmd === "write") { fs.writeFileSync(FILE, render()); console.log("wrote " + FILE); }
  else if (cmd === "check") {
    const cur = fs.existsSync(FILE) ? fs.readFileSync(FILE, "utf8").replace(/\r\n/g, "\n") : "";
    const problems = verifyScenarios(JSON.parse(render())).concat(verifyCtrlC(JSON.parse(render())));
    if (cur !== render()) problems.push("tools/ci-cli-scenarios.json is not what `node tools/ci-cli.js write` writes");
    for (const p of problems) console.error("PROBLEM: " + p);
    process.exit(problems.length ? 1 : 0);
  } else { console.error("usage: node tools/ci-cli.js write|check"); process.exit(2); }
}

module.exports = { NAMED, tokenBytes, Decoder, Editor, storable, remember, runTokens, SCENARIOS, CTRLC, EXIT_HINT, QUIT_STATUS, buildScenarioFile, verifyScenarios, verifyCtrlC, readCli, renderMd, NOT_COVERED, PROMPT, KEY_PLACEHOLDER };
