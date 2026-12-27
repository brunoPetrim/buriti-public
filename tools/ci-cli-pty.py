#!/usr/bin/env python3
"""Drives the interactive Buriti CLI through a pseudo-terminal (manual workflow validate-cli, m31 / D222 draft).

Python 3 standard library only (pty, os, select, termios, subprocess ...): no pexpect, no pip. POSIX only (Linux, macOS): Windows has no
`pty` module and no interactive console on the CI runners, and this script does not pretend otherwise.

What it does, in order (every step prints what it sent, what the terminal showed as printable text and what it expected):
  0. selftest   pure unit checks of this script, then (where `pty` exists) the pty driver against a tiny fake line editor written in Python
  1. setup      `buriti version`, the RELEASE program started on 127.0.0.1 with a throw-away data folder, profile folder and HOME, 4 threads
  2. model      `buriti pull <catalog id>` through the CLI (the program checks the SHA-256; this script checks it again against src/catalog.rs)
  3. editor     the scenarios of tools/ci-cli-scenarios.json (keys, history, paste, what is stored) in ONE `buriti --cli` session, then
                Ctrl+D on an empty line (exits 0) and the Ctrl+C sessions (D222: a typed line is dropped with `^C`, an empty line prints
                the hint, a second Ctrl+C in a row leaves with exit status 130, any key in between disarms it; the process lives otherwise)
  4. history    bounded at 500 lines, 0600, never holds the API key, off with BURITI_CLI_HISTORY=off and with `history --off`, `history --clear`
  5. chat       `chat <model>`: /set, one short question, a non-empty answer that is not an error (never its wording), Up recalls the question,
                the question is NOT in the history file (a chat is kept for the session only)
It writes <out>/cli.json (schema buriti-cli/1; read by tools/ci-cli.js into the section `cli` of the CI report).

The key bytes and the expected screens are NOT written here: they come from tools/ci-cli-scenarios.json, which tools/ci-cli.js generates and
proves against a port of the editor (node --test tools/ci-cli.test.js). This file could not be run on the development machine (Windows,
no Python, no pty): its first real run is the first CI run.

usage: python3 tools/ci-cli-pty.py --bin target/release/buriti [--out ci-out] [--port 8461] [--model qwen2.5-0.5b]
                                   [--chat-timeout 900] [--pull-timeout 1800] [--skip-chat] [--keep-tmp]
       python3 tools/ci-cli-pty.py --self-test
"""
import argparse
import codecs
import hashlib
import json
import os
import platform
import re
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "buriti-cli/1"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[@-~]|\x1b[()][A-Za-z0-9]|\x1b[=>]")


# ------------------------------------------------------------------------------------------------ pure functions (unit tested)
def strip_ansi(text):
    return ANSI_RE.sub("", text)


def visible(text, limit=None):
    """Control characters made visible, so a log shows what really arrived (ESC as <ESC>, CR as <CR>, LF as <LF> plus a real line break)."""
    if limit is not None and len(text) > limit:
        text = text[-limit:]
    out = []
    for ch in text:
        if ch == "\x1b":
            out.append("<ESC>")
        elif ch == "\r":
            out.append("<CR>")
        elif ch == "\n":
            out.append("<LF>\n")
        elif ch < " " or ch == "\x7f":
            out.append("<^%s>" % chr((ord(ch) + 64) % 128))
        else:
            out.append(ch)
    return "".join(out)


def redact(text, secrets):
    for s in secrets:
        if s and len(s) >= 8:
            text = text.replace(s, "<secret>")
    return text


class LineScreen(object):
    """The last row of a terminal, as far as the line editor needs: characters, CR, LF, ESC [ K, ESC [ n D, ESC [ n C (all else ignored)."""

    def __init__(self):
        self.line = []
        self.col = 0
        self.rows = 0
        self._esc = ""

    def _put(self, ch):
        while len(self.line) < self.col:
            self.line.append(" ")
        if self.col < len(self.line):
            self.line[self.col] = ch
        else:
            self.line.append(ch)
        self.col += 1

    def _csi(self, params, final):
        n = 1
        if params.isdigit() and int(params) > 0:
            n = int(params)
        if final == "K":
            mode = params or "0"
            if mode == "0":
                del self.line[self.col:]
            elif mode == "2":
                self.line = []
        elif final == "D":
            self.col = max(0, self.col - n)
        elif final == "C":
            self.col += n

    def feed(self, text):
        for ch in text:
            if self._esc:
                self._esc += ch
                e = self._esc
                if len(e) == 2:
                    if ch != "[":
                        self._esc = ""
                    continue
                if "@" <= ch <= "~":
                    self._csi(e[2:-1], ch)
                    self._esc = ""
                elif len(e) > 40:
                    self._esc = ""
                continue
            if ch == "\x1b":
                self._esc = ch
            elif ch == "\r":
                self.col = 0
            elif ch == "\n":
                self.line = []
                self.rows += 1
            elif ch == "\x08":
                self.col = max(0, self.col - 1)
            elif ch >= " " and ch != "\x7f":
                self._put(ch)

    def text(self):
        return "".join(self.line)


def char_cols(ch):
    """Columns of one character (the same rule as linewidth::char_cols, for the characters the scenarios use)."""
    if unicodedata.combining(ch) or ch in "\u200b\u200c\u200d\u200e\u200f\ufeff":
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class GridScreen(object):
    """A small terminal WITH autowrap for the scenarios that set `cols` (A19): characters (a wide one takes two cells), CR, LF, ESC [ n A / B / C / D,
    ESC [ K and ESC [ J. A row that is exactly full leaves the cursor in the "pending wrap" state (as xterm does) until the next character or move."""

    def __init__(self, cols, first=""):
        self.cols = cols
        self.cells = [[]]
        self.row = 0
        self.col = 0
        self.pending = False
        self._esc = ""
        self.feed(first)

    def _cellrow(self, r):
        while len(self.cells) <= r:
            self.cells.append([])
        return self.cells[r]

    def _put(self, ch):
        n = char_cols(ch)
        if n == 0:
            return
        if self.pending:
            self.pending = False
            self.row += 1
            self.col = 0
        elif self.col + n > self.cols:
            self.row += 1
            self.col = 0
        cells = self._cellrow(self.row)
        while len(cells) < self.col + n:
            cells.append(" ")
        cells[self.col] = ch
        if n == 2:
            cells[self.col + 1] = ""
        self.col += n
        if self.col >= self.cols:
            self.col = self.cols - 1
            self.pending = True

    def _csi(self, params, final):
        n = int(params) if params.isdigit() and int(params) > 0 else 1
        self.pending = False
        if final == "A":
            self.row = max(0, self.row - n)
        elif final == "B":
            self.row += n
            self._cellrow(self.row)
        elif final == "C":
            self.col = min(self.cols - 1, self.col + n)
        elif final == "D":
            self.col = max(0, self.col - n)
        elif final == "K":
            del self._cellrow(self.row)[self.col:]
        elif final == "J":
            del self._cellrow(self.row)[self.col:]
            del self.cells[self.row + 1:]

    def feed(self, text):
        for ch in text:
            if self._esc:
                self._esc += ch
                e = self._esc
                if len(e) == 2:
                    if ch != "[":
                        self._esc = ""
                    continue
                if "@" <= ch <= "~":
                    self._csi(e[2:-1], ch)
                    self._esc = ""
                elif len(e) > 40:
                    self._esc = ""
                continue
            if ch == "\x1b":
                self._esc = ch
            elif ch == "\r":
                self.col = 0
                self.pending = False
            elif ch == "\n":
                self.row += 1
                self._cellrow(self.row)
                self.pending = False
            elif ch >= " " and ch != "\x7f":
                self._put(ch)

    def rows_text(self):
        return ["".join(r).rstrip() for r in self.cells]

    def logical_cursor(self):
        return (self.row + 1, 0) if self.pending else (self.row, self.col)


def grid_matches(grid, rows, cursor):
    want = list(rows)
    got = grid.rows_text()
    while want and want[-1] == "":
        want.pop()
    while got and got[-1] == "":
        got.pop()
    return got == want and grid.logical_cursor() == tuple(cursor)


def screen_matches(screen, prompt, text, cursor):
    return screen.text() == prompt + text and screen.col == len(prompt) + cursor


def catalog_entry(source, entry_id):
    """{id, file, size, sha256} of one entry of src/catalog.rs (read as text), or None."""
    m = re.search(r'id:\s*"%s",' % re.escape(entry_id), source)
    if not m:
        return None
    block = source[m.end():m.end() + 1500]
    nxt = block.find("CatalogEntry {")
    if nxt >= 0:
        block = block[:nxt]
    f = re.search(r'file:\s*"([^"]+)"', block)
    s = re.search(r"size:\s*([0-9_]+)", block)
    h = re.search(r'sha256:\s*"([0-9a-f]{64})"', block)
    if not (f and s and h):
        return None
    return {"id": entry_id, "file": f.group(1), "size": int(s.group(1).replace("_", "")), "sha256": h.group(1)}


def count_token(buf, token, start=0):
    return buf.count(token, start)


def parse_args(argv):
    p = argparse.ArgumentParser(description="Drives the interactive Buriti CLI through a pseudo-terminal (see the header of this file)")
    p.add_argument("--bin", default=os.path.join("target", "release", "buriti"))
    p.add_argument("--out", default=os.environ.get("BURITI_CI_OUT", "ci-out"))
    p.add_argument("--port", type=int, default=8461)
    p.add_argument("--model", default="qwen2.5-0.5b", help="catalog id of the model to pull and chat with")
    p.add_argument("--chat-timeout", type=int, default=900)
    p.add_argument("--pull-timeout", type=int, default=1800)
    p.add_argument("--skip-chat", action="store_true")
    p.add_argument("--keep-tmp", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args(argv)
    if not (1024 <= a.port <= 65535):
        p.error("--port must be 1024 to 65535")
    if not re.match(r"^[A-Za-z0-9._-]+$", a.model):
        p.error("--model must be a catalog id (letters, digits, . _ -)")
    return a


def wait_status(raw):
    """('exit', code) or ('signal', number) from the status of os.waitpid."""
    if os.WIFSIGNALED(raw):
        return ("signal", os.WTERMSIG(raw))
    if os.WIFEXITED(raw):
        return ("exit", os.WEXITSTATUS(raw))
    return ("other", raw)


# ------------------------------------------------------------------------------------------------ the report
class Report(object):
    def __init__(self, out_dir, secrets):
        self.out_dir = out_dir
        self.secrets = secrets
        self.sections = {}
        self.cur = None
        self.notes = []
        self.model = None
        self.binary = None

    def log(self, msg):
        sys.stdout.write(redact(str(msg), self.secrets) + "\n")
        sys.stdout.flush()

    def section(self, name, what):
        self.cur = {"what": what, "steps": [], "facts": {}}
        self.sections[name] = self.cur
        self.log("")
        self.log("=== %s: %s ===" % (name, what))

    def fact(self, key, value):
        self.cur["facts"][key] = value

    def step(self, name, ok, detail="", t0=None):
        ms = int((time.monotonic() - t0) * 1000) if t0 is not None else None
        label = "PASS" if ok is True else "FAIL" if ok is False else "SKIP"
        detail = redact(str(detail), self.secrets)
        self.log("[%s] %s%s" % (label, name, (" -- " + detail.splitlines()[0]) if detail else ""))
        if ok is False and detail and len(detail.splitlines()) > 1:
            self.log("\n".join("      " + ln for ln in detail.splitlines()[1:]))
        entry = {"name": name, "ok": ok}
        if detail:
            entry["detail"] = detail[:1800]
        if ms is not None:
            entry["ms"] = ms
        self.cur["steps"].append(entry)

    def summary(self):
        s = {"passed": 0, "failed": 0, "skipped": 0}
        for sec in self.sections.values():
            for st in sec["steps"]:
                s["passed" if st["ok"] is True else "failed" if st["ok"] is False else "skipped"] += 1
        return s

    def write(self):
        os.makedirs(self.out_dir, exist_ok=True)
        doc = {
            "schema": SCHEMA, "platform": sys.platform, "arch": platform.machine(), "python": platform.python_version(),
            "binary": self.binary, "model": self.model, "summary": self.summary(), "sections": self.sections, "notes": self.notes,
        }
        with open(os.path.join(self.out_dir, "cli.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
        return doc


# ------------------------------------------------------------------------------------------------ the pseudo-terminal
class PtySession(object):
    """A program on the other side of a pseudo-terminal that this script plays. POSIX only."""

    def __init__(self, argv, env, cwd, rows=24, cols=200):
        import fcntl
        import pty
        import termios
        self._termios = termios
        self.buf = bytearray()
        self.screen = LineScreen()
        self.grid = None  # a GridScreen while a scenario with `cols` runs
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.eof = False
        self.status = None
        pid, fd = pty.fork()
        if pid == 0:
            try:
                signal.signal(signal.SIGINT, signal.SIG_DFL)  # a CI shell may have left it ignored; the program must see the default
                os.chdir(cwd)
                try:
                    fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                except Exception:
                    pass
                os.execvpe(argv[0], argv, env)
            except BaseException:
                pass
            os._exit(127)
        self.pid = pid
        self.fd = fd
        try:
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        except Exception:
            pass

    def pump(self, timeout):
        if self.eof:
            return
        try:
            r, _, _ = select.select([self.fd], [], [], timeout)
        except (OSError, ValueError):
            self.eof = True
            return
        if not r:
            return
        try:
            data = os.read(self.fd, 4096)
        except OSError:
            self.eof = True
            return
        if not data:
            self.eof = True
            return
        self.buf.extend(data)
        text = self._dec.decode(data)
        self.screen.feed(text)
        if self.grid is not None:
            self.grid.feed(text)

    def resize(self, cols, rows=24):
        """Changes the size of the terminal (the program asks for the width at every repaint)."""
        import fcntl
        fcntl.ioctl(self.fd, self._termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def send(self, data, pause=0.04):
        os.write(self.fd, data)
        end = time.monotonic() + pause
        while time.monotonic() < end:
            self.pump(0.01)

    def mark(self):
        return len(self.buf)

    def text_since(self, mark):
        return bytes(self.buf[mark:]).decode("utf-8", "replace")

    def count_since(self, token, mark):
        return self.buf.count(token, mark)

    def wait_for(self, pred, timeout):
        end = time.monotonic() + timeout
        while True:
            if pred():
                return True
            left = end - time.monotonic()
            if left <= 0 or self.eof:
                return pred()
            self.pump(min(left, 0.2))

    def _poll_status(self):
        if self.status is None:
            try:
                pid, raw = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.status = ("other", 0)
                return
            if pid != 0:
                self.status = wait_status(raw)
        return self.status

    def wait_exit(self, timeout):
        end = time.monotonic() + timeout
        while True:
            if self._poll_status() is not None:
                for _ in range(5):
                    self.pump(0.05)
                return self.status
            if time.monotonic() >= end:
                return None
            if self.eof:
                time.sleep(0.05)
            else:
                self.pump(0.1)

    def tty_flags(self):
        """(canonical mode on, echo on) as the program has left the terminal, or None when this system cannot say."""
        try:
            t = self._termios.tcgetattr(self.fd)
            lflag = t[3]
            return (bool(lflag & self._termios.ICANON), bool(lflag & self._termios.ECHO))
        except Exception:
            return None

    def kill(self):
        """Only the process this object started."""
        if self._poll_status() is None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except OSError:
                pass
            for _ in range(50):
                if self._poll_status() is not None:
                    break
                time.sleep(0.05)
        try:
            os.close(self.fd)
        except OSError:
            pass

    def close(self):
        self.kill()


def tail_report(sess, secrets, mark=0, limit=2048):
    t = sess.text_since(mark)
    return "last %d bytes of the terminal output as printable text:\n%s" % (limit, redact(visible(t, limit), secrets))


def drive_ctrl_c_session(sess, sc, prompt, hint, quit_status, log):
    """Plays one Ctrl+C session of tools/ci-cli-scenarios.json on a session that is at (or about to show) its first prompt.
    Per step: the screen, how many times the hint line has been printed since the start (cumulative), whether the program left (with
    `quit_status`). A session that never leaves must still be alive at the end and then leaves with Ctrl+D (status 0). Returns the problems."""
    problems = []
    ptok = prompt_token(prompt)
    if not sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60):
        return ["the first prompt did not arrive in 60 s"]
    hint_b = hint.encode("utf-8")
    left = False
    for i, step in enumerate(sc["steps"]):
        for tok, hx in zip(step["tokens"], step["send"]):
            log("    send %s" % tok)
            sess.send(bytes.fromhex(hx))
        want = step["hints"]
        if step["ends"]:
            left = True
            st = sess.wait_exit(20)
            if st != ("exit", quit_status):
                problems.append("step %d: expected the program to leave with exit status %d, got %r" % (i, quit_status, st))
        else:
            scr = step["screen"]
            if scr is not None:
                ok = sess.wait_for(lambda: screen_matches(sess.screen, prompt, scr["text"], scr["cursor"]), 5)
                if not ok:
                    problems.append("step %d screen: expected %r with the cursor at column %d, got %r at column %d" % (i, prompt + scr["text"], len(prompt) + scr["cursor"], sess.screen.text(), sess.screen.col))
            sess.wait_for(lambda: sess.count_since(hint_b, 0) >= want, 5)
            sess.pump(0.15)
            if sess.status is None and sess._poll_status() is not None:
                problems.append("step %d: the program is gone (status %r) but it must stay alive" % (i, sess.status))
        got = sess.count_since(hint_b, 0)
        if got != want:
            problems.append("step %d: the hint line was printed %d time(s), expected %d" % (i, got, want))
        if step["shows_c"] and "^C" not in sess.text_since(0):
            problems.append("step %d: '^C' was not shown" % i)
    if not left:
        sess.send(b"\x04")
        st = sess.wait_exit(20)
        if st != ("exit", 0):
            problems.append("Ctrl+D on the empty prompt after the session: expected exit status 0, got %r" % (st,))
    return problems


# ------------------------------------------------------------------------------------------------ a stand-in for the line editor (self test)
FAKE_EDITOR = r'''
import os, signal, sys, tty
tty.setraw(0)
P = "buriti> "
HINT = "(press Ctrl+C again, or Ctrl+D, to exit)"
buf = []
cur = 0
armed = False
def out(s):
    os.write(1, s.encode("utf-8"))
def render():
    s = "\r" + P + "".join(buf) + "\x1b[K"
    back = len(buf) - cur
    if back > 0:
        s += "\x1b[%dD" % back
    out(s)
render()
while True:
    d = os.read(0, 64)
    if not d:
        break
    i = 0
    while i < len(d):
        b = d[i]
        if b != 0x03:
            armed = False
        if b == 0x1b and d[i + 1:i + 2] == b"[":
            f = d[i + 2:i + 3]
            if f == b"D" and cur > 0:
                cur -= 1
            elif f == b"C" and cur < len(buf):
                cur += 1
            elif f == b"H":
                cur = 0
            elif f == b"F":
                cur = len(buf)
            i += 3
            render()
            continue
        if b == 0x0d:
            line = "".join(buf)
            out("\r\n")
            out("ran: " + line + "\r\n")
            buf = []
            cur = 0
        elif b == 0x7f:
            if cur > 0:
                cur -= 1
                del buf[cur]
        elif b == 0x04:
            if not buf:
                out("\r\n")
                sys.exit(0)
        elif b == 0x03:
            if buf:
                out("^C\r\n")
                buf = []
                cur = 0
                armed = False
            elif armed:
                out("^C\r\n")
                sys.exit(130)
            else:
                out("^C\r\n" + HINT + "\r\n")
                armed = True
        elif 0x20 <= b < 0x7f:
            buf.insert(cur, chr(b))
            cur += 1
        i += 1
        render()
'''


def unit_tests():
    """(name, ok, detail) of the pure parts. Every check compares with a value written by hand."""
    res = []

    def check(name, cond, detail=""):
        res.append((name, bool(cond), "" if cond else detail))

    check("strip_ansi removes CSI sequences", strip_ansi("a\x1b[Kb\x1b[3Dc\x1b[1;5C") == "abc")
    check("visible shows ESC, CR and LF", visible("\x1b[D\r\n\x03") == "<ESC>[D<CR><LF>\n<^C>", repr(visible("\x1b[D\r\n\x03")))
    check("visible keeps only the last bytes", visible("0123456789", 4) == "6789")
    check("redact hides a secret and ignores short ones", redact("x buriti-abcdef y ab", ["buriti-abcdef", "ab"]) == "x <secret> y ab")
    sc = LineScreen()
    sc.feed("\rburiti> \x1b[K")
    check("screen: empty prompt", sc.text() == "buriti> " and sc.col == 8, repr((sc.text(), sc.col)))
    sc.feed("\rburiti> abc\x1b[K\x1b[2D")
    check("screen: text and cursor moved back", sc.text() == "buriti> abc" and sc.col == 9, repr((sc.text(), sc.col)))
    sc.feed("\rburiti> aXbc\x1b[K\x1b[2D")
    check("screen: a repaint replaces the row", sc.text() == "buriti> aXbc" and sc.col == 10, repr((sc.text(), sc.col)))
    sc.feed("\rburiti> a\x1b[K")
    check("screen: ESC [ K clears to the end", sc.text() == "buriti> a" and sc.col == 9, repr((sc.text(), sc.col)))
    sc2 = LineScreen()
    sc2.feed("\rburiti> a\x1b")
    sc2.feed("[K\x1b[2")
    sc2.feed("C")
    check("screen: an escape cut between two reads", sc2.text() == "buriti> a" and sc2.col == 11, repr((sc2.text(), sc2.col)))
    sc3 = LineScreen()
    sc3.feed("\rburiti> a\r\nran: a\r\n\rburiti> \x1b[K")
    check("screen: LF starts a new row", sc3.text() == "buriti> " and sc3.rows == 2, repr((sc3.text(), sc3.rows)))
    sc4 = LineScreen()
    sc4.feed("\rburiti> aço\x1b[K\x1b[1D")
    check("screen: a non-ASCII character is one column", screen_matches(sc4, "buriti> ", "aço", 2))
    check("screen_matches needs the text AND the cursor", not screen_matches(sc4, "buriti> ", "aço", 3) and not screen_matches(sc4, "buriti> ", "ao", 2))
    sample = 'CatalogEntry {\n id: "other",\n file: "o.gguf",\n size: 1_000,\n sha256: "' + "a" * 64 + '",\n},\nCatalogEntry {\n id: "qwen2.5-0.5b",\n name: "Q",\n file: "q.gguf",\n url: "u",\n size: 491_400_032,\n sha256: "' + "b" * 64 + '",\n}'
    e = catalog_entry(sample, "qwen2.5-0.5b")
    check("catalog_entry reads file, size and hash of the right entry", e == {"id": "qwen2.5-0.5b", "file": "q.gguf", "size": 491400032, "sha256": "b" * 64}, repr(e))
    check("catalog_entry: unknown id is None", catalog_entry(sample, "nope") is None)
    try:
        with open(os.path.join(HERE, "..", "src", "catalog.rs"), encoding="utf-8") as f:
            real = catalog_entry(f.read(), "qwen2.5-0.5b")
        check("catalog_entry on the real src/catalog.rs finds Qwen 2.5 0.5B", real is not None and real["file"].endswith(".gguf") and real["size"] > 400000000, repr(real))
    except IOError:
        pass
    g = GridScreen(10, "> ")
    g.feed("abcdefgh")
    check("grid: a row that is exactly full waits to wrap", g.rows_text() == ["> abcdefgh"] and g.logical_cursor() == (1, 0), repr((g.rows_text(), g.logical_cursor())))
    g.feed(" \r\x1b[J")
    check("grid: a blank and CR move to the next row, ESC [ J clears it", g.rows_text() == ["> abcdefgh", ""] and g.logical_cursor() == (1, 0), repr((g.rows_text(), g.logical_cursor())))
    g = GridScreen(10, "> ")
    g.feed("abcdefg\u65e5")
    check("grid: a wide character that does not fit goes to the next row", g.rows_text() == ["> abcdefg", "\u65e5"] and g.logical_cursor() == (1, 2), repr((g.rows_text(), g.logical_cursor())))
    g.feed("\x1b[1A\r\x1b[3C")
    check("grid: cursor up, CR and forward", g.logical_cursor() == (0, 3), repr(g.logical_cursor()))
    check("grid_matches compares the rows (trailing empty rows ignored) and the cursor", grid_matches(g, ["> abcdefg", "\u65e5", ""], (0, 3)) and not grid_matches(g, ["> abcdefg", "\u65e5"], (0, 4)))
    check("char_cols: ASCII 1, accent 1, CJK 2, combining 0", (char_cols("a"), char_cols("\u00e9"), char_cols("\u65e5"), char_cols("\u0301")) == (1, 1, 2, 0))
    a = parse_args(["--bin", "b", "--port", "9000", "--skip-chat"])
    check("parse_args", a.bin == "b" and a.port == 9000 and a.skip_chat and a.model == "qwen2.5-0.5b" and a.chat_timeout == 900)
    if hasattr(os, "WIFSIGNALED"):
        check("wait_status", wait_status(0) == ("exit", 0) and wait_status(2) == ("signal", 2) and wait_status(256 * 3) == ("exit", 3))
    try:
        with open(os.path.join(HERE, "ci-cli-scenarios.json"), encoding="utf-8") as f:
            sf = json.load(f)
        ok = sf["schema"] == "buriti-cli-scenarios/1" and len(sf["scenarios"]) > 10 and len(sf["ctrl_c"]) >= 5 and sf["quit_status"] == 130 and bool(sf["exit_hint"])
        for scn in sf["ctrl_c"]:
            for st in scn["steps"]:
                ok = ok and len(st["send"]) == len(st["tokens"]) and all(isinstance(bytes.fromhex(h), bytes) for h in st["send"])
        for scn in sf["scenarios"]:
            for st in scn["steps"]:
                ok = ok and len(st["send"]) == len(st["tokens"]) and all(isinstance(bytes.fromhex(h), bytes) for h in st["send"])
        check("the scenario file loads and every hex string decodes", ok)
    except (IOError, ValueError, KeyError) as e2:
        check("the scenario file loads and every hex string decodes", False, repr(e2))
    return res


def pty_self_test(rep):
    """The pty driver against FAKE_EDITOR: proves the driver, not the program. Skipped where `pty` does not exist."""
    try:
        import pty  # noqa: F401
    except ImportError:
        rep.step("pty driver self test", None, "the pty module does not exist on this system")
        return
    env = dict(os.environ)
    prompt = "buriti> "
    token = ("\r" + prompt + "\x1b[K").encode()
    t0 = time.monotonic()
    s = PtySession([sys.executable, "-c", FAKE_EDITOR], env, os.getcwd())
    try:
        ok = s.wait_for(lambda: s.count_since(token, 0) >= 1, 20)
        rep.step("fake editor: the first prompt arrives", ok, tail_report(s, rep.secrets) if not ok else "", t0)
        if not ok:
            return
        flags = s.tty_flags()
        rep.step("fake editor: the terminal is raw while the program waits for a key", None if flags is None else (flags == (False, False)), "flags (canonical, echo) = %r" % (flags,))
        s.send(b"ab")
        s.send(b"\x1b[D")
        s.send(b"X")
        ok = s.wait_for(lambda: screen_matches(s.screen, prompt, "aXb", 2), 5)
        rep.step("fake editor: typing, Left, typing shows 'aXb' with the cursor after the X", ok, "screen %r col %d" % (s.screen.text(), s.screen.col) + "\n" + tail_report(s, rep.secrets) if not ok else "", t0)
        m = s.mark()
        s.send(b"\r")
        ok = s.wait_for(lambda: "ran: aXb" in s.text_since(m) and s.count_since(token, m) >= 1, 5)
        rep.step("fake editor: Enter runs the line and the prompt comes back", ok, tail_report(s, rep.secrets, m) if not ok else "", t0)
        s.send(b"\x04")
        st = s.wait_exit(10)
        rep.step("fake editor: Ctrl+D on an empty line exits with 0", st == ("exit", 0), "status %r" % (st,), t0)
    finally:
        s.close()
    # the Ctrl+C sessions of the scenario file, played against the fake editor (it follows the same rules as the program: drop the
    # line, hint on an empty line, a second Ctrl+C in a row leaves with 130): proves the driver and the expectations, not the program
    try:
        with open(os.path.join(HERE, "ci-cli-scenarios.json"), encoding="utf-8") as f:
            sf = json.load(f)
    except (IOError, ValueError) as e:
        rep.step("fake editor: the Ctrl+C sessions", False, "could not read the scenario file: %r" % (e,))
        return
    for sc in sf["ctrl_c"]:
        t1 = time.monotonic()
        s = PtySession([sys.executable, "-c", FAKE_EDITOR], env, os.getcwd())
        try:
            problems = drive_ctrl_c_session(s, sc, prompt, sf["exit_hint"], sf["quit_status"], lambda m: None)
            rep.step("fake editor, Ctrl+C session %s" % sc["id"], not problems, "\n".join(problems) + "\n" + tail_report(s, rep.secrets) if problems else "", t1)
        finally:
            s.close()


# ------------------------------------------------------------------------------------------------ the real run
class Lab(object):
    def __init__(self, args, rep):
        self.args = args
        self.rep = rep
        self.root = tempfile.mkdtemp(prefix="buriti-cli-")
        self.home = os.path.join(self.root, "home")
        self.profile = os.path.join(self.root, "profile")
        self.fakehome = os.path.join(self.root, "hometmp")
        for d in (self.home, self.profile, self.fakehome):
            os.makedirs(d, exist_ok=True)
        self.bin = os.path.abspath(args.bin)
        self.server = None
        self.server_log = os.path.join(self.root, "server.log")
        self.key = ""
        self.history = os.path.join(self.home, "cli-history.bin")  # encrypted: read it with `buriti history --json`
        self.old_history = os.path.join(self.home, "cli-history.txt")  # the plain-text file of earlier versions

    def env(self, **extra):
        e = {k: v for k, v in os.environ.items() if not k.startswith("BURITI_")}
        e.update({"HOME": self.fakehome, "BURITI_HOME": self.home, "BURITI_KEY_FILE": os.path.join(self.profile, "key.bin"),
                  "BURITI_PORT": str(self.args.port), "BURITI_NO_BROWSER": "1", "TERM": "xterm-256color", "NO_COLOR": "1"})
        for k, v in extra.items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = v
        return e

    def run_cli(self, argv, timeout=120, env=None):
        try:
            r = subprocess.run([self.bin] + argv, env=env or self.env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except subprocess.TimeoutExpired:
            return -1, "", "timeout after %d s" % timeout
        return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")

    def read_history(self):
        if not os.path.exists(self.history) and not os.path.exists(self.old_history):
            return None
        rc, out, err = self.run_cli(["history", "--json"], 60)
        try:
            return json.loads(out)["entries"] if rc == 0 else None
        except (ValueError, KeyError):
            return None

    def start_server(self):
        logf = open(self.server_log, "wb")
        self.server = subprocess.Popen([self.bin], env=self.env(), stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
        session = os.path.join(self.profile, "cli-session-%d.json" % self.args.port)
        end = time.monotonic() + 120
        while time.monotonic() < end:
            if self.server.poll() is not None:
                return False, "the program exited with %r" % (self.server.returncode,)
            try:
                with socket.create_connection(("127.0.0.1", self.args.port), timeout=1):
                    if os.path.exists(session):
                        return True, ""
            except OSError:
                pass
            time.sleep(0.5)
        return False, "no answer on 127.0.0.1:%d and no session file after 120 s" % self.args.port

    def stop_server(self):
        if self.server is None or self.server.poll() is not None:
            return
        try:
            self.server.send_signal(signal.SIGINT)
            self.server.wait(timeout=30)
        except Exception:
            try:
                self.server.kill()
                self.server.wait(timeout=10)
            except Exception:
                pass

    def server_tail(self):
        try:
            with open(self.server_log, "rb") as f:
                return "server output (last 1500 bytes):\n" + redact(visible(f.read()[-1500:].decode("utf-8", "replace")), self.rep.secrets)
        except IOError:
            return ""

    def spawn(self, extra_env=None, argv=None):
        env = self.env(**(extra_env or {}))
        return PtySession(argv or [self.bin, "--cli"], env, self.root)


def prompt_token(prompt):
    return ("\r" + prompt + "\x1b[K").encode("utf-8")


def run_scenario(lab, sess, sc, prompt, state):
    """One scenario of the file; a scenario with `cols` runs in a terminal of that width (then back to 200 columns)."""
    cols = sc.get("cols")
    if not cols:
        return run_scenario_inner(lab, sess, sc, prompt, state)
    sess.resize(cols)
    sess.grid = GridScreen(cols, prompt)
    try:
        return run_scenario_inner(lab, sess, sc, prompt, state)
    finally:
        sess.grid = None
        sess.resize(200)


def run_scenario_inner(lab, sess, sc, prompt, state):
    """One scenario of the file. Returns (problems, restart_needed). `state['expected']` is the history file as it must be."""
    rep = lab.rep
    problems = []
    rep.log("  scenario %s: %s" % (sc["id"], sc["what"]))
    ph = state["placeholder"].encode()
    mark0 = sess.mark()
    for i, step in enumerate(sc["steps"]):
        mark_step = sess.mark()
        for tok, hx in zip(step["tokens"], step["send"]):
            rep.log("    send %s" % (tok if len(tok) < 90 else tok[:87] + "..."))
            sess.send(bytes.fromhex(hx).replace(ph, lab.key.encode()))
        scr = step["screen"]
        if scr is not None and "rows" in scr:
            # a line wider than the terminal: the rows and the cursor of the grid emulator (rows include the prompt)
            ok = sess.wait_for(lambda: sess.grid is not None and grid_matches(sess.grid, scr["rows"], scr["cursor_rc"]), 5)
            got = sess.grid.rows_text() if sess.grid is not None else None
            rep.log("    rows %s: %r cursor %r (expected %r cursor %r)" % ("ok" if ok else "DIFFERENT", got, sess.grid.logical_cursor() if sess.grid is not None else None, scr["rows"], scr["cursor_rc"]))
            if not ok:
                problems.append("step %d rows: expected %r with the cursor at %r, got %r at %r" % (i, scr["rows"], scr["cursor_rc"], got, sess.grid.logical_cursor() if sess.grid is not None else None))
        elif scr is not None:
            shown = scr.get("prompt", prompt)  # the prompt of an open reverse search replaces the normal one
            ok = sess.wait_for(lambda: screen_matches(sess.screen, shown, scr["text"], scr["cursor"]), 5)
            rep.log("    screen %s: %r col %d (expected %r col %d)" % ("ok" if ok else "DIFFERENT", sess.screen.text(), sess.screen.col, shown + scr["text"], len(shown) + scr["cursor"]))
            if not ok:
                problems.append("step %d screen: expected %r with the cursor at column %d, got %r at column %d" % (i, shown + scr["text"], len(shown) + scr["cursor"], sess.screen.text(), sess.screen.col))
        for want in step.get("printed", []):
            seen = sess.wait_for(lambda: want in strip_ansi(sess.text_since(mark_step)), 5)
            rep.log("    printed %r: %s" % (want, "ok" if seen else "MISSING"))
            if not seen:
                problems.append("step %d: the program did not print %r" % (i, want))
    if sc["enter"]:
        mark0 = sess.mark()
        rep.log("    send Enter")
        sess.send(b"\r")
        need = 1
    else:
        need = sc["submits"]
    tok = prompt_token(prompt)
    back = sess.wait_for(lambda: sess.count_since(tok, mark0) >= need, 30)
    restart = False
    if not back:
        got = sess.count_since(tok, mark0)
        problems.append("the prompt came back %d time(s), expected %d (30 s)" % (got, need))
        restart = True
    out = strip_ansi(sess.text_since(mark0))
    for want in sc["output_contains"]:
        if want not in out:
            problems.append("the program did not print %r" % want)
    expected = (state["expected"] + sc["stored"])[-state["max_entries"]:]
    actual = lab.read_history()
    if actual is None:
        actual = []
    if actual != expected:
        problems.append("history file: expected %d line(s) ending with %r, found %d line(s) ending with %r" % (len(expected), expected[-3:], len(actual), actual[-3:]))
        state["expected"] = actual  # do not blame every later scenario for one failure
    else:
        state["expected"] = expected
    if problems:
        rep.log(tail_report(sess, rep.secrets, mark0))
    return problems, restart


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    rep = Report(args.out, [])
    if args.self_test:
        rep.section("selftest", "pure functions and the pty driver against a fake editor")
        for name, ok, detail in unit_tests():
            rep.step(name, ok, detail)
        pty_self_test(rep)
        s = rep.summary()
        rep.log("self test: %d passed, %d failed, %d skipped" % (s["passed"], s["failed"], s["skipped"]))
        return 1 if s["failed"] else 0

    rep.binary = args.bin
    rep.section("selftest", "pure functions of this script and the pty driver against a fake editor (a driver bug must not look like a program bug)")
    for name, ok, detail in unit_tests():
        rep.step(name, ok, detail)
    try:
        import pty  # noqa: F401
        have_pty = True
    except ImportError:
        have_pty = False
    if have_pty:
        pty_self_test(rep)
    if not os.path.isfile(args.bin):
        rep.section("setup", "the program under test")
        rep.step("the release executable exists", False, "not found: %s" % args.bin)
        rep.write()
        return 1
    if not have_pty:
        rep.section("setup", "the program under test")
        rep.step("a pseudo-terminal can be opened", None, "this system has no `pty` module (Windows); the CLI was not driven; nothing is faked")
        rep.write()
        return 0
    with open(os.path.join(HERE, "ci-cli-scenarios.json"), encoding="utf-8") as f:
        scen = json.load(f)
    lab = Lab(args, rep)
    prompt = scen["prompt"]
    try:
        return run_all(args, rep, lab, scen, prompt)
    finally:
        lab.stop_server()
        if not args.keep_tmp:
            shutil.rmtree(lab.root, ignore_errors=True)
        rep.write()
        s = rep.summary()
        rep.log("")
        rep.log("validate-cli: %d passed, %d failed, %d skipped" % (s["passed"], s["failed"], s["skipped"]))


def run_all(args, rep, lab, scen, prompt):
    # ---------------------------------------------------------------- setup
    rep.section("setup", "version, the program started on 127.0.0.1 with a throw-away data folder, profile folder and HOME")
    t0 = time.monotonic()
    rc, out, err = lab.run_cli(["version"], 60)
    rep.step("`buriti version` prints the version", rc == 0 and out.strip().startswith("buriti "), "rc=%d stdout=%r stderr=%r" % (rc, out[:200], err[:200]), t0)
    t0 = time.monotonic()
    ok, why = lab.start_server()
    rep.step("the release program starts and writes its session file (port %d)" % args.port, ok, why + "\n" + lab.server_tail() if not ok else "", t0)
    if not ok:
        return 1
    key_file = os.path.join(lab.profile, "api-key.txt")
    try:
        with open(key_file, encoding="utf-8") as f:
            lab.key = f.read().strip()
    except IOError:
        lab.key = ""
    rep.secrets.append(lab.key)
    rep.step("the API key exists in the profile folder (it is never printed in this log)", len(lab.key) >= 32, "length %d" % len(lab.key), t0)
    if len(lab.key) < 32:
        return 1
    t0 = time.monotonic()
    rc, out, err = lab.run_cli(["config", "set", "threads", "4"], 60)
    rep.step("`buriti config set threads 4` (generation uses 4 threads)", rc == 0 and "threads = 4" in out, "rc=%d stdout=%r stderr=%r" % (rc, out[:200], err[:300]), t0)

    # ---------------------------------------------------------------- model
    rep.section("model", "one tiny catalog model pulled through the CLI (the program checks the SHA-256; this script checks it again)")
    entry = None
    try:
        with open(os.path.join(HERE, "..", "src", "catalog.rs"), encoding="utf-8") as f:
            entry = catalog_entry(f.read(), args.model)
    except IOError:
        pass
    rep.step("the catalog entry %s is found in src/catalog.rs (file, size, SHA-256)" % args.model, entry is not None, "" if entry else "no such entry; the model checks below use only the program's own check")
    rep.model = entry
    t0 = time.monotonic()
    try:
        rc, out, err = lab.run_cli(["pull", args.model], args.pull_timeout)
    except subprocess.TimeoutExpired:
        rc, out, err = -1, "", "timeout after %d s" % args.pull_timeout
    rep.step("`buriti pull %s` exits 0" % args.model, rc == 0, "rc=%d stdout(last)=%r stderr(last)=%r" % (rc, out[-300:], err[-500:]), t0)
    if rc != 0:
        rep.log(lab.server_tail())
    if rc == 0 and entry:
        path = os.path.join(lab.home, "models", entry["file"])
        t0 = time.monotonic()
        try:
            size = os.path.getsize(path)
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            digest = h.hexdigest()
        except IOError as e:
            size, digest = -1, repr(e)
        rep.step("the file on disk has the size and the SHA-256 of the catalog", size == entry["size"] and digest == entry["sha256"], "size %d (expected %d), sha256 %s (expected %s)" % (size, entry["size"], digest, entry["sha256"]), t0)
    rc2, out2, err2 = lab.run_cli(["list"], 60)
    rep.step("`buriti list` shows the model", rc2 == 0 and (entry["file"][:-5] if entry else args.model.split("-")[0]) in out2, "rc=%d stdout=%r" % (rc2, out2[:400]))
    rc3, out3, err3 = lab.run_cli(["pull", args.model], 120)
    rep.step("a second `buriti pull` says it is already installed", rc3 == 0 and "already installed" in out3.lower(), "rc=%d stdout=%r" % (rc3, out3[:300]))
    if rc != 0:
        return 1

    # ---------------------------------------------------------------- editor
    rep.section("editor", "the line editor of `buriti --cli` through a pseudo-terminal: keys, history walk, paste, what is stored")
    state = {"expected": [], "max_entries": scen["max_entries"], "placeholder": scen["key_placeholder"]}
    ptok = prompt_token(prompt)
    t0 = time.monotonic()
    sess = lab.spawn()
    ok = sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    rep.step("`buriti --cli` shows its prompt %r" % prompt, ok, tail_report(sess, rep.secrets) if not ok else "", t0)
    if not ok:
        sess.close()
        return 1
    flags = sess.tty_flags()
    rep.step("the terminal is in raw mode (no canonical mode, no echo) while the prompt waits for a key", None if flags is None else flags == (False, False), "flags (canonical, echo) = %r" % (flags,))
    for sc in scen["scenarios"]:
        t0 = time.monotonic()
        problems, restart = run_scenario(lab, sess, sc, prompt, state)
        rep.step("%s: %s" % (sc["id"], sc["what"]), not problems, "\n".join(problems), t0)
        if restart:
            rep.log("  (the session is replaced after this failure)")
            sess.close()
            sess = lab.spawn()
            sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    t0 = time.monotonic()
    sess.send(b"exit\r")
    st = sess.wait_exit(20)
    state["expected"] = (state["expected"] + ["exit"])[-state["max_entries"]:]
    rep.step("`exit` leaves the prompt with exit code 0 (and is stored)", st == ("exit", 0) and lab.read_history() == state["expected"], "status %r; history tail %r" % (st, (lab.read_history() or [])[-2:]) + ("\n" + tail_report(sess, rep.secrets) if st != ("exit", 0) else ""), t0)
    sess.close()

    # Ctrl+D on an empty line
    t0 = time.monotonic()
    before = lab.read_history()
    sess = lab.spawn()
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    sess.send(b"\x04")
    st = sess.wait_exit(20)
    rep.step("Ctrl+D on an empty line closes the prompt: exit code 0, nothing stored", st == ("exit", 0) and lab.read_history() == before, "status %r" % (st,) + "\n" + tail_report(sess, rep.secrets) if st != ("exit", 0) else "status %r" % (st,), t0)
    sess.close()

    # Ctrl+C (D222): a line with text is dropped, an empty line gets a hint, a second Ctrl+C in a row leaves with status 130. One fresh
    # session per case; the sessions are in the scenario file (ctrl_c) and proven against a port of the editor by tools/ci-cli.js.
    for sc in scen["ctrl_c"]:
        t0 = time.monotonic()
        sess = lab.spawn()
        problems = drive_ctrl_c_session(sess, sc, prompt, scen["exit_hint"], scen["quit_status"], rep.log)
        unchanged = lab.read_history() == before
        if not unchanged:
            problems.append("the history file changed (a Ctrl+C session must store nothing)")
        rep.step("%s: %s" % (sc["id"], sc["what"]), not problems, "\n".join(problems) + "\n" + tail_report(sess, rep.secrets) if problems else "", t0)
        sess.close()

    # ---------------------------------------------------------------- history
    rep.section("history", "the history file: bounded, private, without the API key, off by variable and by command, cleared by command")
    seed = ["h%04d" % i for i in range(520)]
    with open(lab.old_history, "w", encoding="utf-8") as f:  # the program takes these lines over and deletes the file
        f.write("\n".join(seed) + "\n")
    t0 = time.monotonic()
    sess = lab.spawn()
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    mark = sess.mark()
    sess.send(b"e25 last\r")
    sess.wait_for(lambda: sess.count_since(ptok, mark) >= 1, 30)
    sess.send(b"\x04")
    sess.wait_exit(20)
    lines = lab.read_history() or []
    exp = (seed + ["e25 last"])[-500:]
    rep.step("520 stored lines plus one new line: the file keeps the newest 500 (h0021 ... e25 last)", lines == exp, "found %d line(s), first %r, last %r; expected 500, first %r" % (len(lines), lines[:1], lines[-1:], exp[0]), t0)
    try:
        with open(lab.history, "rb") as f:
            raw = f.read()
        rep.step("the history file is encrypted and the plain-text one is gone", b"h0100" not in raw and not os.path.exists(lab.old_history), "")
        mode = stat.S_IMODE(os.stat(lab.history).st_mode)
        rep.step("the history file has mode 0600 (written by the program)", mode == 0o600, "mode %o" % mode)
    except OSError as e:
        rep.step("the history file has mode 0600 (written by the program)", False, repr(e))
    sess.close()
    # `buriti history` lists what is stored (non-terminal use)
    rc, out, err = lab.run_cli(["history", "--json"], 60)
    try:
        j = json.loads(out)
        rep.step("`buriti history --json` lists 500 entries, enabled", rc == 0 and len(j["entries"]) == 500 and j["enabled"] is True, "rc=%d entries=%d enabled=%r" % (rc, len(j["entries"]), j.get("enabled")))
    except ValueError:
        rep.step("`buriti history --json` lists 500 entries, enabled", False, "not JSON: %r" % out[:300])

    base = lab.read_history()
    digest0 = hashlib.sha256("\n".join(base or []).encode("utf-8")).hexdigest()
    # off by variable
    t0 = time.monotonic()
    sess = lab.spawn(extra_env={"BURITI_CLI_HISTORY": "off"})
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    mark = sess.mark()
    sess.send(b"e26 off\r")
    back = sess.wait_for(lambda: sess.count_since(ptok, mark) >= 1, 30)
    sess.send(b"\x1b[A")  # Up: with the history off there is nothing to recall
    time.sleep(0.3)
    sess.pump(0.2)
    recalled = sess.screen.text() != prompt
    sess.send(b"\x04")
    sess.wait_exit(20)
    rep.step("BURITI_CLI_HISTORY=off: the line is not stored and Up recalls nothing", back and lab.read_history() == base and not recalled, "prompt back=%s, file unchanged=%s, screen after Up %r" % (back, lab.read_history() == base, sess.screen.text()), t0)
    sess.close()
    rc, out, err = lab.run_cli(["history"], 60, env=lab.env(BURITI_CLI_HISTORY="off"))
    rep.step("`buriti history` with BURITI_CLI_HISTORY=off says the history is off", rc == 0 and "History is off." in out, "rc=%d tail=%r" % (rc, out[-120:]))
    # off by command
    rc, out, err = lab.run_cli(["history", "--off"], 60)
    rep.step("`buriti history --off` exits 0", rc == 0 and "does not remember" in out, "rc=%d stdout=%r" % (rc, out[:200]))
    t0 = time.monotonic()
    sess = lab.spawn()
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    mark = sess.mark()
    sess.send(b"e27 marker\r")
    back = sess.wait_for(lambda: sess.count_since(ptok, mark) >= 1, 30)
    sess.send(b"\x04")
    sess.wait_exit(20)
    rep.step("after `history --off` a typed line is not stored", back and lab.read_history() == base, "prompt back=%s, file unchanged=%s" % (back, lab.read_history() == base), t0)
    sess.close()
    rc, out, err = lab.run_cli(["history", "--on"], 60)
    rep.step("`buriti history --on` exits 0", rc == 0 and "remembers" in out, "rc=%d stdout=%r" % (rc, out[:200]))
    t0 = time.monotonic()
    sess = lab.spawn()
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    mark = sess.mark()
    sess.send(b"e28 on\r")
    sess.wait_for(lambda: sess.count_since(ptok, mark) >= 1, 30)
    sess.send(b"\x04")
    sess.wait_exit(20)
    after = lab.read_history() or []
    rep.step("after `history --on` a typed line is stored again (and the file stays at 500 lines)", after[-1:] == ["e28 on"] and len(after) == 500, "last %r, %d line(s)" % (after[-1:], len(after)), t0)
    sess.close()
    # the key
    hist_text = "\n".join(after)
    rep.step("the API key is nowhere in the history file", lab.key not in hist_text and lab.key not in "\n".join(lab.read_history() or []), "")
    # clear
    rc, out, err = lab.run_cli(["history", "--clear"], 60)
    rep.step("`buriti history --clear` deletes the file", rc == 0 and "History deleted." in out and not os.path.exists(lab.history), "rc=%d stdout=%r file exists=%s" % (rc, out[:200], os.path.exists(lab.history)))
    rc, out, err = lab.run_cli(["history"], 60)
    rep.step("`buriti history` after the clear says nothing is stored", rc == 0 and "No commands stored yet." in out, "rc=%d stdout=%r" % (rc, out[:200]))
    rc, out, err = lab.run_cli(["history", "--json"], 60)
    try:
        j = json.loads(out)
        rep.step("`buriti history --json` after the clear: no entries, enabled", rc == 0 and j["entries"] == [] and j["enabled"] is True, "rc=%d json=%r" % (rc, out[:200]))
    except ValueError:
        rep.step("`buriti history --json` after the clear: no entries, enabled", False, "not JSON: %r" % out[:300])

    # ---------------------------------------------------------------- chat
    rep.section("chat", "`chat <model>` in the prompt with the small model: /set, one short question, the answer, the session history")
    if args.skip_chat:
        rep.step("chat with the model", None, "--skip-chat")
        return 1 if rep.summary()["failed"] else 0
    return run_chat(args, rep, lab, prompt, ptok)


def run_chat(args, rep, lab, prompt, ptok):
    chat_prompt = ">>> "
    ctok = prompt_token(chat_prompt)
    question = "Say hello in one short sentence."
    t0 = time.monotonic()
    sess = lab.spawn()
    sess.wait_for(lambda: sess.count_since(ptok, 0) >= 1, 60)
    mark = sess.mark()
    sess.send(("chat %s\r" % args.model).encode())
    ok = sess.wait_for(lambda: sess.count_since(ctok, mark) >= 1, args.chat_timeout)
    out = strip_ansi(sess.text_since(mark))
    rep.step("`chat %s` loads the model and shows the %r prompt (up to %d s)" % (args.model, chat_prompt, args.chat_timeout), ok and "Chat with" in out, tail_report(sess, rep.secrets, mark) + "\n" + lab.server_tail() if not ok else "", t0)
    if not ok:
        sess.close()
        return 1
    rep.step("the chat used the running instance (it did not start a second one)", "No Buriti instance is running" not in out, "" if "No Buriti instance is running" not in out else out[-300:])
    mark = sess.mark()
    sess.send(b"/set max_tokens 40\r")
    ok = sess.wait_for(lambda: sess.count_since(ctok, mark) >= 1, 30)
    out = strip_ansi(sess.text_since(mark))
    rep.step("`/set max_tokens 40` is answered inside the chat", ok and "max_tokens = 40" in out, tail_report(sess, rep.secrets, mark) if not (ok and "max_tokens = 40" in out) else "")
    t0 = time.monotonic()
    mark = sess.mark()
    sess.send(question.encode() + b"\r")
    seen_cooked = False
    end = time.monotonic() + args.chat_timeout
    while time.monotonic() < end and sess.count_since(ctok, mark) < 1:
        sess.pump(0.1)
        fl = sess.tty_flags()
        if fl == (True, True):
            seen_cooked = True
        if sess.eof:
            break
    answered = sess.count_since(ctok, mark) >= 1
    raw = sess.text_since(mark)
    answer = ""
    if answered:
        after_echo = raw.split("\r\n", 1)[1] if "\r\n" in raw else ""
        cut = after_echo.rfind("\r" + chat_prompt)
        answer = strip_ansi(after_echo[:cut] if cut >= 0 else after_echo).strip()
    is_error = bool(re.search(r"(^|\n)\s*error: ", answer))
    shown = answer if len(answer) <= 300 else answer[:300] + "..."
    rep.step("one short question gets an answer back and the prompt returns (up to %d s)" % args.chat_timeout, answered and bool(answer) and not is_error,
             "answer (%d chars, wording NOT checked): %r" % (len(answer), shown) if answered else tail_report(sess, rep.secrets, mark) + "\n" + lab.server_tail(), t0)
    rep.fact("answer_chars", len(answer))
    rep.fact("answer_seconds_noisy", round(time.monotonic() - t0, 1))
    rep.step("the terminal was back in canonical mode with echo while the answer was printed (sampled: only seen when the answer took long enough)", True if seen_cooked else None, "" if seen_cooked else "not observed in the samples; not a failure")
    if answered:
        sess.send(b"\x1b[A")
        ok = sess.wait_for(lambda: screen_matches(sess.screen, chat_prompt, question, len(question)), 5)
        rep.step("Up in the chat recalls the question (the chat keeps its own history for the session)", ok, "screen %r col %d\n%s" % (sess.screen.text(), sess.screen.col, tail_report(sess, rep.secrets, mark)) if not ok else "")
        sess.send(b"\x15")
        sess.wait_for(lambda: screen_matches(sess.screen, chat_prompt, "", 0), 5)
        mark = sess.mark()
        sess.send(b"/bye\r")
        ok = sess.wait_for(lambda: sess.count_since(ptok, mark) >= 1, 30)
        rep.step("/bye returns to the command prompt", ok, tail_report(sess, rep.secrets, mark) if not ok else "")
        sess.send(b"exit\r")
    st = sess.wait_exit(30)
    rep.step("`exit` ends the CLI with exit code 0", st == ("exit", 0), "status %r" % (st,))
    sess.close()
    lines = lab.read_history() or []
    exp = ["chat %s" % args.model, "exit"]
    rep.step("the history file holds the command lines only: what was typed to the model (question, /set, /bye) is not stored", lines == exp and not any(question in ln for ln in lines), "found %r, expected %r" % (lines, exp))
    rep.step("the API key is not in the history file", lab.key not in "\n".join(lines))
    return 1 if rep.summary()["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
