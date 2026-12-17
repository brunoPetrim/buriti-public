// Chat message renderer (D213): fenced code boxes with a copy button, light markdown, and the raw/formatted switch.
//
// Two layers, so the first can be tested in Node without a browser:
//   1. PARSING (pure functions): splitFences(), parseBlocks(), inline(), units(). Text in, plain objects out.
//   2. DRAWING: blockEl() and renderRich(). They build DOM elements ONLY through the `h(tag, props, ...kids)` helper the page passes in,
//      and strings only ever become text nodes. The model's text is NEVER parsed as HTML: no innerHTML, no outerHTML, no links made
//      active. A markdown link [text](https://x) is shown as `text (https://x)` in plain text; images are not loaded.
// The saved history is not touched: the original text stays what is stored; this file only decides how it is shown.
(function (root) {
  "use strict";
  const MAXDEPTH = 6;

  // ---------------------------------------------------------------- fences
  // A fence is a line of 3 or more backticks (or tildes), up to 3 spaces of indent, then an optional info string (the language). It closes
  // with a line of the same character, at least as long, and nothing else: so a block opened with 4 backticks can hold lines of 3.
  // A block that is still open at the end of the text (the answer is still streaming) is returned with open: true.
  function splitFences(text) {
    const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let buf = [], code = [], fence = null;
    const flush = () => { if (buf.length) { out.push({ t: "text", s: buf.join("\n") }); buf = []; } };
    for (const line of lines) {
      if (!fence) {
        const m = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
        if (m && !(m[1][0] === "`" && m[2].includes("`"))) {
          flush();
          fence = { ch: m[1][0], len: m[1].length, lang: (m[2].trim().split(/\s+/)[0] || "").slice(0, 40) };
          code = [];
          continue;
        }
        buf.push(line);
      } else {
        const m = /^ {0,3}(`{3,}|~{3,})[ \t]*$/.exec(line);
        if (m && m[1][0] === fence.ch && m[1].length >= fence.len) { out.push({ t: "code", lang: fence.lang, s: code.join("\n"), open: false }); fence = null; continue; }
        code.push(line);
      }
    }
    if (fence) out.push({ t: "code", lang: fence.lang, s: code.join("\n"), open: true });
    else flush();
    return out;
  }

  // ---------------------------------------------------------------- inline
  function findClose(s, from, mark, c) {
    for (let k = from; k < s.length; k++) {
      if (s[k] === "\\") { k++; continue; }
      if (s[k] === "`") { let r = 1; while (s[k + r] === "`") r++; const e = s.indexOf("`".repeat(r), k + r); if (e < 0) { k += r - 1; continue; } k = e + r - 1; continue; }
      if (k > from && s.startsWith(mark, k) && !/\s/.test(s[k - 1])) {
        if (c === "_" && /[A-Za-z0-9]/.test(s[k + mark.length] || "")) continue;
        if (mark.length === 1 && s[k + 1] === c) { k++; continue; } // the `**` of a bold inside an italic
        return k;
      }
    }
    return -1;
  }
  function inline(s, depth = 0) {
    s = String(s);
    const out = [];
    let txt = "", i = 0;
    const n = s.length;
    const flush = () => { if (txt) { out.push({ k: "t", s: txt }); txt = ""; } };
    while (i < n) {
      const c = s[i];
      if (c === "\\" && i + 1 < n && /[\\`*_{}\[\]()#+\-.!|~>]/.test(s[i + 1])) { txt += s[i + 1]; i += 2; continue; }
      if (c === "`") {
        let r = 1; while (s[i + r] === "`") r++;
        const e = s.indexOf("`".repeat(r), i + r);
        if (e > 0 && s[e + r] !== "`") {
          flush();
          let body = s.slice(i + r, e);
          if (body.length > 1 && body[0] === " " && body[body.length - 1] === " ") body = body.slice(1, -1);
          out.push({ k: "code", s: body });
          i = e + r; continue;
        }
        txt += "`".repeat(r); i += r; continue;
      }
      if (depth < MAXDEPTH) {
        if (c === "*" || c === "_") {
          const dbl = s[i + 1] === c, mark = dbl ? c + c : c;
          const after = s[i + mark.length], prev = i ? s[i - 1] : "";
          if (after && !/\s/.test(after) && !(c === "_" && /[A-Za-z0-9]/.test(prev))) {
            const j = findClose(s, i + mark.length, mark, c);
            if (j > 0) { flush(); out.push({ k: dbl ? "b" : "i", c: inline(s.slice(i + mark.length, j), depth + 1) }); i = j + mark.length; continue; }
          }
        }
        if (c === "~" && s[i + 1] === "~" && s[i + 2] && !/\s/.test(s[i + 2])) {
          const j = s.indexOf("~~", i + 2);
          if (j > i + 2 && !/\s/.test(s[j - 1])) { flush(); out.push({ k: "del", c: inline(s.slice(i + 2, j), depth + 1) }); i = j + 2; continue; }
        }
        if (c === "[") {
          const m = /^\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/.exec(s.slice(i, i + 2200));
          if (m) { flush(); out.push(...inline(m[1], depth + 1), { k: "t", s: " (" + m[2] + ")" }); i += m[0].length; continue; }
        }
      }
      txt += c; i++;
    }
    flush();
    return out;
  }

  // ---------------------------------------------------------------- blocks
  const reHeading = /^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$/;
  const reHr = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
  const reItem = /^([ \t]*)([-*+]|\d{1,9}[.)])[ \t]+(.*)$/;
  const reQuote = /^ {0,3}>[ \t]?(.*)$/;
  const reSep = /^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;
  const blank = (l) => /^[ \t]*$/.test(l);
  const indentOf = (s) => s.replace(/\t/g, "    ").length;

  function splitRow(line) {
    let s = line.trim();
    if (s.startsWith("|")) s = s.slice(1);
    if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
    const cells = [];
    let cur = "", tick = 0;
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === "\\" && s[i + 1] === "|") { cur += "|"; i++; continue; }
      if (c === "`") { let r = 1; while (s[i + r] === "`") r++; if (!tick) tick = r; else if (tick === r) tick = 0; cur += s.slice(i, i + r); i += r - 1; continue; }
      if (c === "|" && !tick) { cells.push(cur.trim()); cur = ""; continue; }
      cur += c;
    }
    cells.push(cur.trim());
    return cells;
  }
  const isSep = (l) => l.includes("-") && reSep.test(l);

  function buildList(lines) {
    const first = reItem.exec(lines.find((l) => reItem.test(l)));
    const mk = (m) => ({ k: "list", ordered: /^\d/.test(m[2]), start: /^\d/.test(m[2]) ? parseInt(m[2], 10) : 1, items: [] });
    const root = mk(first);
    const stack = [{ indent: indentOf(first[1]), list: root }];
    let last = null;
    for (const line of lines) {
      if (blank(line)) continue;
      const m = reItem.exec(line);
      if (m) {
        const ind = indentOf(m[1]);
        while (stack.length > 1 && ind < stack[stack.length - 1].indent) stack.pop();
        let top = stack[stack.length - 1];
        if (ind >= top.indent + 2 && top.list.items.length) {
          const sub = mk(m);
          top.list.items[top.list.items.length - 1].kids.push(sub);
          stack.push({ indent: ind, list: sub });
          top = stack[stack.length - 1];
        }
        last = { text: m[3], kids: [] };
        top.list.items.push(last);
      } else if (last) {
        last.text += "\n" + line.trim();
      }
    }
    const done = (list) => ({ k: "list", ordered: list.ordered, start: list.start, items: list.items.map((it) => ({ c: inline(it.text), kids: it.kids.map(done) })) });
    return done(root);
  }

  function parseBlocks(text, depth = 0) {
    const lines = String(text).replace(/\r\n?/g, "\n").split("\n");
    const out = [];
    let para = [];
    const flushPara = () => { if (para.length) { out.push({ k: "p", c: inline(para.join("\n")) }); para = []; } };
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (blank(line)) { flushPara(); i++; continue; }
      let m;
      if ((m = reHeading.exec(line))) { flushPara(); out.push({ k: "h", level: m[1].length, c: inline(m[2]) }); i++; continue; }
      if (reHr.test(line)) { flushPara(); out.push({ k: "hr" }); i++; continue; }
      if (line.includes("|") && i + 1 < lines.length && isSep(lines[i + 1]) && splitRow(line).length === splitRow(lines[i + 1]).length) {
        flushPara();
        const head = splitRow(line);
        const align = splitRow(lines[i + 1]).map((c) => (c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : c.startsWith(":") ? "left" : ""));
        i += 2;
        const rows = [];
        while (i < lines.length && !blank(lines[i]) && lines[i].includes("|")) {
          const r = splitRow(lines[i]);
          while (r.length < head.length) r.push("");
          rows.push(r.slice(0, head.length).map((c) => inline(c)));
          i++;
        }
        out.push({ k: "table", head: head.map((c) => inline(c)), align, rows });
        continue;
      }
      if (reQuote.test(line) && depth < MAXDEPTH) {
        flushPara();
        const q = [];
        while (i < lines.length && reQuote.test(lines[i])) { q.push(reQuote.exec(lines[i])[1]); i++; }
        out.push({ k: "quote", blocks: parseBlocks(q.join("\n"), depth + 1) });
        continue;
      }
      if (reItem.test(line)) {
        flushPara();
        const l = [];
        while (i < lines.length) {
          const x = lines[i];
          if (blank(x)) { let j = i; while (j < lines.length && blank(lines[j])) j++; if (j < lines.length && (reItem.test(lines[j]) || /^[ \t]{2,}\S/.test(lines[j]))) { i = j; continue; } break; }
          if (reItem.test(x) || /^[ \t]+\S/.test(x)) { l.push(x); i++; continue; }
          break;
        }
        out.push(buildList(l));
        continue;
      }
      para.push(line); i++;
    }
    flushPara();
    return out;
  }

  // The top-level pieces of a message, each with a `key` that changes only when the piece changes: while an answer streams, the
  // pieces before the last one keep their key, so their DOM is reused (text selection and focus survive, and a long answer is not rebuilt).
  function units(text) {
    const list = [];
    for (const seg of splitFences(text)) {
      if (seg.t === "code") list.push({ key: "c" + (seg.open ? "o" : "") + "\u0001" + seg.lang + "\u0001" + seg.s, b: { k: "code", lang: seg.lang, s: seg.s, open: seg.open } });
      else for (const b of parseBlocks(seg.s)) list.push({ key: "m" + JSON.stringify(b), b });
    }
    return list;
  }

  // ---------------------------------------------------------------- syntax highlighting
  // A small lexer per language, no dependencies. It only SPLITS the code into pieces and names each piece with a class from a fixed list
  // (the pieces always join back into exactly the original text); the drawing layer shows each piece as a text node, in a <span> when it has a class.
  // Languages: JavaScript, TypeScript, JSON, Go, Rust, Python, Java, PHP, HTML (with the <script> and <style> inside it), CSS, shell/curl, markdown,
  // Kotlin, C, C++, C#, SQL, YAML, TOML, Dockerfile, PowerShell (A18).
  // Anything else, and anything over MAX_HL characters, is shown as plain text. It is meant to make an answer easier to read, not to be a parser:
  // an unusual construct can get the wrong colour, but never a wrong character.
  const MAX_HL = 40000;
  const CLASSES = new Set(["com", "kw", "str", "num", "ty", "fn", "key", "tag", "var", "flag"]);
  const re = (src, flags) => new RegExp(src, "y" + (flags || ""));
  const words = (s) => new Set(s.split(/\s+/).filter(Boolean));
  const WS = { re: re("[ \\t\\r\\n]+"), c: "" };
  const cLine = { re: re("//[^\\n]*"), c: "com" };
  const cBlock = { re: re("/\\*[\\s\\S]*?(?:\\*/|$)"), c: "com" };
  const hashLine = { re: re("#[^\\n]*"), c: "com" };
  const dq = { re: re('"(?:\\\\.|[^"\\\\\\n])*"?'), c: "str" };
  const sq = { re: re("'(?:\\\\.|[^'\\\\\\n])*'?"), c: "str" };
  const tpl = { re: re("`(?:\\\\[\\s\\S]|[^`\\\\])*`?"), c: "str" };
  const num = { re: re("\\b(?:0[xX][0-9a-fA-F_]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b"), c: "num" };
  function ident(kw, ty, opts) {
    return { re: re("[A-Za-z_$\\u00c0-\\uffff][\\w$\\u00c0-\\uffff]*"), c: (m, code, i) => {
      const w = m[0], lw = opts && opts.ci ? w.toLowerCase() : w;
      if (kw && kw.has(lw)) return "kw";
      if (ty && ty.has(lw)) return "ty";
      if (/^\s*\(/.test(code.slice(i + w.length, i + w.length + 40))) return "fn";
      if (!(opts && opts.noCaps) && /^[A-Z]/.test(w) && /[a-z]/.test(w)) return "ty"; // PascalCase names; ALL_CAPS constants stay plain
      return "";
    } };
  }
  // Helpers of the A18 languages. A rule with `multi(code, i)` returns null (no match) or { n, toks } (n characters, already split); a rule
  // whose `c` function returns null also declines, and the next rule is tried.
  const lineHead = (code, i) => (i <= 0 ? "" : code.slice(code.lastIndexOf("\n", i - 1) + 1, i));
  const nestedBlock = { multi: (code, i) => {
    if (code[i] !== "/" || code[i + 1] !== "*") return null;
    let d = 1, j = i + 2;
    while (j < code.length && d > 0) {
      if (code[j] === "/" && code[j + 1] === "*") { d++; j += 2; }
      else if (code[j] === "*" && code[j + 1] === "/") { d--; j += 2; }
      else j++;
    }
    j = Math.min(j, code.length);
    return { n: j - i, toks: [{ c: "com", s: code.slice(i, j) }] };
  } };
  // JavaScript template literal: the text is a string, ${ and } are marked, the expression inside is lexed as JavaScript (nested up to any depth)
  const tplx = { multi: (code, i) => {
    if (code[i] !== "`") return null;
    const toks = [], n = code.length;
    const push = (c, a, b) => { if (b > a) toks.push({ c, s: code.slice(a, b) }); };
    let j = i + 1, from = i;
    while (j < n) {
      const ch = code[j];
      if (ch === "\\") { j += 2; continue; }
      if (ch === "`") { j++; push("str", from, j); return { n: j - i, toks }; }
      if (ch === "$" && code[j + 1] === "{") {
        push("str", from, j); push("var", j, j + 2);
        let depth = 1, k = j + 2;
        while (k < n && depth > 0) {
          const c2 = code[k];
          if (c2 === "{") { depth++; k++; }
          else if (c2 === "}") { depth--; k++; }
          else if (c2 === '"' || c2 === "'") { k++; while (k < n && code[k] !== c2 && code[k] !== "\n") k += code[k] === "\\" ? 2 : 1; k++; }
          else if (c2 === "`") { const x = tplx.multi(code, k); k += x.n; }
          else k++;
        }
        k = Math.min(k, n);
        const closed = depth === 0, innerEnd = closed ? k - 1 : k;
        for (const t of lex(code.slice(j + 2, innerEnd), RULES.js)) toks.push(t);
        if (closed) push("var", k - 1, k);
        from = k; j = k; continue;
      }
      j++;
    }
    push("str", from, n);
    return { n: n - i, toks };
  } };
  const KW_BEFORE_RE = words("return typeof instanceof in of new delete void throw case do else yield await");
  // a regular expression literal: only where an expression can start (after an operator, a bracket, a comma or such a keyword)
  const regexLit = { re: re("/(?![/*])(?:\\\\.|\\[(?:\\\\.|[^\\]\\\\\\n])*\\]|[^/\\\\\\n\\[])+/[a-z]*"), c: (m, code, i) => {
    let k = i - 1;
    while (k >= 0 && " \t\r\n".includes(code[k])) k--;
    if (k < 0) return "str";
    const p = code[k];
    if (/[\w$]/.test(p)) {
      let a = k; while (a > 0 && /[\w$]/.test(code[a - 1])) a--;
      return KW_BEFORE_RE.has(code.slice(a, k + 1)) ? "str" : null;
    }
    return ")]\"'`".includes(p) ? null : "str";
  } };
  const preproc = { re: re("#[ \\t]*[A-Za-z_]\\w*"), c: (m, code, i) => (/^[ \t]*$/.test(lineHead(code, i)) ? "kw" : null) };
  const includeHdr = { re: re("<[^>\\n]*>"), c: (m, code, i) => (/^[ \t]*#[ \t]*(?:include|import)[ \t]*$/.test(lineHead(code, i)) ? "str" : null) };
  const cNum = { re: re("(?:0[xX][0-9a-fA-F']+|0[bB][01']+|\\d[\\d']*(?:\\.\\d*)?(?:[eE][+-]?\\d+)?|\\.\\d+)[uUlLfFzZ]*\\b"), c: "num" };
  const KW_JS = words("break case catch class const continue debugger default delete do else export extends finally for function if import in instanceof let new of return super switch this throw try typeof var void while with yield async await static get set null true false undefined NaN Infinity from as");
  const KW_TS = new Set([...KW_JS, ...words("interface type enum implements namespace declare readonly public private protected abstract keyof infer is satisfies override")]);
  const TY_TS = words("any unknown never string number boolean object symbol bigint void");
  const KW_GO = words("break default func interface select case defer go map struct chan else goto package switch const fallthrough if range type continue for import return var nil true false iota");
  const TY_GO = words("string int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64 uintptr float32 float64 complex64 complex128 bool byte rune error any comparable");
  const KW_RUST = words("as async await break const continue crate dyn else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while");
  const KW_C = words("auto break case const continue default do else enum extern for goto if inline register restrict return sizeof static struct switch typedef union volatile while true false NULL nullptr");
  const TY_C = words("char double float int long short signed unsigned void bool _Bool size_t ssize_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t uintptr_t intptr_t ptrdiff_t FILE wchar_t");
  const KW_CPP = new Set([...KW_C, ...words("alignas alignof and and_eq asm bitand bitor catch class compl concept consteval constexpr constinit const_cast co_await co_return co_yield decltype delete dynamic_cast explicit export final friend mutable namespace new noexcept not not_eq operator or or_eq override private protected public reinterpret_cast requires static_assert static_cast template this thread_local throw try typeid typename using virtual xor xor_eq")]);
  const TY_CPP = new Set([...TY_C, ...words("char8_t char16_t char32_t string string_view wstring vector map set unordered_map unordered_set list array pair tuple optional variant unique_ptr shared_ptr weak_ptr nullptr_t auto")]);
  const KW_CS = words("abstract as base break case catch checked class const continue default delegate do else enum event explicit extern false finally fixed for foreach goto if implicit in interface internal is lock namespace new null operator out override params private protected public readonly ref return sealed sizeof stackalloc static struct switch this throw true try typeof unchecked unsafe using virtual volatile while var async await record partial yield nameof with when required init get set");
  const TY_CS = words("bool byte char decimal double float int long object sbyte short string uint ulong ushort void dynamic");
  const KW_KT = words("as break class continue do else false for fun if in interface is null object package return super this throw true try typealias typeof val var when while by catch constructor finally get import init set abstract actual annotation companion const crossinline data enum expect external final infix inline inner internal lateinit noinline open operator out override private protected public reified sealed suspend tailrec vararg");
  const TY_KT = words("Int Long Short Byte Float Double Boolean Char String Unit Any Nothing Array List Map Set MutableList MutableMap MutableSet Pair Triple Sequence Regex Result");
  const KW_SQL = words("select from where and or not in is null like between exists case when then else end as on join inner left right full outer cross natural using group by order having limit offset union all distinct intersect except insert into values update set delete create alter drop table view index database schema column add constraint primary key foreign references unique check default if begin commit rollback transaction with recursive over partition asc desc true false returning truncate grant revoke explain analyze cascade restrict trigger procedure function returns return declare cursor for while loop temporary temp materialized replace rename to escape ilike similar any some collate top");
  const TY_SQL = words("int integer bigint smallint tinyint serial bigserial decimal numeric real float double precision varchar char text boolean bool date time timestamp timestamptz datetime interval json jsonb uuid blob bytea bit money nvarchar nchar");
  const KW_DOCKER = words("from run cmd label maintainer expose env add copy entrypoint volume user workdir arg onbuild stopsignal healthcheck shell");
  const KW_PS = words("begin break catch class continue data do dynamicparam else elseif end enum exit filter finally for foreach from function if in param process return switch throw trap try until using var while workflow");
  const OP_PS = words("eq ne gt ge lt le like notlike match notmatch contains notcontains in notin replace and or not xor is isnot as band bor bxor bnot shl shr split join f ceq cne cgt cge clt cle clike cmatch ieq ine igt ige ilt ile ilike imatch");
  const TY_RUST = words("i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char str String Vec Option Result Box Some None Ok Err");
  const KW_PY = words("and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case self");
  const TY_PY = words("int str float list dict set tuple bool bytes object type");
  const KW_JAVA = words("abstract assert boolean break byte case catch char class const continue default do double else enum extends final finally float for goto if implements import instanceof int interface long native new package private protected public return short static strictfp super switch synchronized this throw throws transient try void volatile while var record sealed permits yield true false null");
  const KW_PHP = words("abstract and array as break callable case catch class clone const continue declare default die do echo else elseif empty enddeclare endfor endforeach endif endswitch endwhile extends final finally fn for foreach function global goto if implements include include_once instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return static switch throw trait try unset use var while xor yield true false null self parent");
  const KW_SH = words("if then else elif fi for while until do done case esac function in export local return exit sudo set unset source echo cd");

  const RULES = {
    js: [WS, cLine, cBlock, tplx, dq, sq, regexLit, num, ident(KW_JS)],
    ts: [WS, cLine, cBlock, tplx, dq, sq, regexLit, num, ident(KW_TS, TY_TS)],
    json: [WS, cLine, cBlock, { re: re('"(?:\\\\.|[^"\\\\\\n])*"(?=\\s*:)'), c: "key" }, dq, { re: re("-?\\b\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?\\b"), c: "num" }, { re: re("\\b(?:true|false|null)\\b"), c: "kw" }],
    go: [WS, cLine, cBlock, tpl, dq, sq, num, ident(KW_GO, TY_GO)],
    rust: [WS, cLine, nestedBlock, dq, { re: re("'(?:\\\\.|[^'\\\\\\n])'"), c: "str" }, { re: re("'[A-Za-z_]\\w*\\b"), c: "ty" }, { re: re("#!?\\[[^\\]\\n]*\\]?"), c: "fn" }, { re: re("[A-Za-z_]\\w*!(?=[(\\[{])"), c: "fn" }, num, ident(KW_RUST, TY_RUST)],
    python: [WS, hashLine, { re: re('[rRbBfFuU]{0,2}"""[\\s\\S]*?(?:"""|$)'), c: "str" }, { re: re("[rRbBfFuU]{0,2}'''[\\s\\S]*?(?:'''|$)"), c: "str" },
      { re: re('[rRbBfFuU]{1,2}"(?:\\\\.|[^"\\\\\\n])*"?'), c: "str" }, { re: re("[rRbBfFuU]{1,2}'(?:\\\\.|[^'\\\\\\n])*'?"), c: "str" }, dq, sq, { re: re("@[A-Za-z_][\\w.]*"), c: "fn" }, num, ident(KW_PY, TY_PY)],
    java: [WS, cLine, cBlock, { re: re('"""[\\s\\S]*?(?:"""|$)'), c: "str" }, dq, sq, { re: re("@[A-Za-z_]\\w*"), c: "fn" }, num, ident(KW_JAVA)],
    php: [WS, { re: re("<\\?php|<\\?=|\\?>"), c: "kw" }, cLine, hashLine, cBlock, dq, sq, { re: re("\\$[A-Za-z_]\\w*"), c: "var" }, num, ident(KW_PHP)],
    shell: [WS, hashLine, { re: re('"(?:\\\\[\\s\\S]|[^"\\\\])*"?'), c: "str" }, { re: re("'[^']*'?"), c: "str" }, { re: re("\\$(?:\\{[^}\\n]*\\}?|[A-Za-z_]\\w*|[0-9@#?$!*-])"), c: "var" },
      { re: re("https?://[^\\s'\"\\\\]+"), c: "str" }, { re: re("--?[A-Za-z][\\w-]*"), c: "flag" }, { re: re("\\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\\b"), c: "kw" }, num,
      { re: re("[A-Za-z_][\\w./-]*"), c: (m, code, i) => {
        if (KW_SH.has(m[0])) return "kw";
        let k = i - 1; while (k >= 0 && (code[k] === " " || code[k] === "\t")) k--;
        return k < 0 || "\n|&;(".includes(code[k]) ? "fn" : "";
      } }],
    kotlin: [WS, cLine, nestedBlock, { re: re('"""[\\s\\S]*?(?:"""|$)'), c: "str" }, dq, sq, { re: re("@[A-Za-z_]\\w*"), c: "fn" }, { re: re("(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)[uUlLfF]*\\b"), c: "num" }, ident(KW_KT, TY_KT)],
    c: [WS, cLine, cBlock, preproc, includeHdr, dq, sq, cNum, ident(KW_C, TY_C)],
    cpp: [WS, cLine, cBlock, preproc, includeHdr, { re: re('R"([^()\\\\\\s]{0,16})\\([\\s\\S]*?\\)\\1"'), c: "str" }, dq, sq, cNum, ident(KW_CPP, TY_CPP)],
    csharp: [WS, cLine, cBlock, preproc, { re: re('"""[\\s\\S]*?(?:"""|$)'), c: "str" }, { re: re('(?:\\$@|@\\$|@)"(?:""|[^"])*"?'), c: "str" }, { re: re('\\$"(?:\\\\.|[^"\\\\\\n])*"?'), c: "str" }, dq, sq,
      { re: re("(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)[uUlLfFdDmM]*\\b"), c: "num" }, ident(KW_CS, TY_CS)],
    sql: [WS, { re: re("--[^\\n]*"), c: "com" }, cBlock, { re: re("\\$(\\w*)\\$[\\s\\S]*?(?:\\$\\1\\$|$)"), c: "str" }, { re: re("'(?:''|[^'])*'?"), c: "str" },
      { re: re('"(?:""|[^"\\n])*"?'), c: "var" }, { re: re("`[^`\\n]*`?"), c: "var" }, { re: re("@\\w+|\\$\\d+"), c: "var" },
      { re: re(":[A-Za-z_]\\w*"), c: (m, code, i) => (code[i - 1] === ":" ? null : "var") }, num, ident(KW_SQL, TY_SQL, { ci: true, noCaps: true })],
    yaml: [WS, { re: re("#[^\\n]*"), c: (m, code, i) => (i === 0 || " \t\n".includes(code[i - 1]) ? "com" : null) },
      { re: re("(?:---|\\.\\.\\.)(?=[ \\t\\r\\n]|$)"), c: (m, code, i) => (lineHead(code, i) === "" ? "kw" : null) },
      { re: re("(?:\"(?:\\\\.|[^\"\\\\\\n])*\"|'(?:''|[^'\\n])*'|[^\\s#:'\"\\[\\]{},&*!|>%@`-][^:\\n#]*?)(?=[ \\t]*:(?:[ \\t\\r\\n]|$))"), c: (m, code, i) => (/^[ \t]*(?:-[ \t]+)*(?:\? )?$/.test(lineHead(code, i)) ? "key" : null) },
      dq, { re: re("'(?:''|[^'\\n])*'?"), c: "str" }, { re: re("[&*][\\w-]+"), c: "var" }, { re: re("!{1,2}[\\w./-]*"), c: "ty" },
      { re: re("[|>][-+0-9]*(?=[ \\t]*(?:#[^\\n]*)?(?:\\r?\\n|$))"), c: (m, code, i) => (/(?::|-)[ \t]*$/.test(lineHead(code, i)) ? "kw" : null) },
      { re: re("(?:true|false|null|True|False|Null|TRUE|FALSE|NULL|yes|no|on|off|~)(?=[ \\t]*(?:[#,\\]}\\r\\n]|$))"), c: "kw" },
      { re: re("[-+]?(?:0[xX][0-9a-fA-F]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)(?=[ \\t]*(?:[#,\\]}\\r\\n]|$))"), c: "num" },
      { re: re("[A-Za-z_][\\w.-]*"), c: "" }],
    toml: [WS, hashLine, { re: re("\\[\\[?[^\\]\\n]*\\]?\\]?"), c: (m, code, i) => (/^[ \t]*$/.test(lineHead(code, i)) ? "ty" : null) },
      { re: re('"(?:\\\\.|[^"\\\\\\n])*"(?=[ \\t]*[=.])'), c: (m, code, i) => (/^[ \t]*(?:[\w.-]+[ \t]*\.[ \t]*)*$/.test(lineHead(code, i)) ? "key" : null) },
      { re: re('"""[\\s\\S]*?(?:"""|$)'), c: "str" }, { re: re("'''[\\s\\S]*?(?:'''|$)"), c: "str" }, dq, { re: re("'[^'\\n]*'?"), c: "str" },
      { re: re("[A-Za-z0-9_-]+(?:[ \\t]*\\.[ \\t]*[A-Za-z0-9_-]+)*(?=[ \\t]*=)"), c: (m, code, i) => (/^[ \t]*$/.test(lineHead(code, i)) ? "key" : null) },
      { re: re("\\d{4}-\\d{2}-\\d{2}(?:[Tt ]\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?(?:[Zz]|[+-]\\d{2}:\\d{2})?)?|\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?"), c: "num" },
      { re: re("\\b(?:true|false)\\b"), c: "kw" },
      { re: re("[-+]?(?:0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|\\d[\\d_]*(?:\\.\\d[\\d_]*)?(?:[eE][+-]?\\d+)?|inf|nan)(?![\\w.-])"), c: "num" },
      { re: re("[A-Za-z_][\\w-]*"), c: "" }],
    dockerfile: [WS, { re: re("#[^\\n]*"), c: (m, code, i) => (/^[ \t]*$/.test(lineHead(code, i)) ? "com" : null) }, dq, { re: re("'[^'\\n]*'?"), c: "str" },
      { re: re("\\$(?:\\{[^}\\n]*\\}?|[A-Za-z_]\\w*)"), c: "var" }, { re: re("--?[A-Za-z][\\w-]*"), c: "flag" }, num,
      { re: re("[A-Za-z_][\\w.-]*"), c: (m, code, i) => {
        const lw = m[0].toLowerCase(), head = lineHead(code, i);
        if (KW_DOCKER.has(lw) && (/^[ \t]*$/.test(head) || /^[ \t]*onbuild[ \t]+$/i.test(head))) return "kw";
        return lw === "as" && /^[ \t]*from\b/i.test(head) ? "kw" : "";
      } }],
    powershell: [WS, { re: re("<#[\\s\\S]*?(?:#>|$)"), c: "com" }, hashLine, { re: re('@"[ \\t]*\\r?\\n[\\s\\S]*?(?:\\r?\\n"@|$)'), c: "str" }, { re: re("@'[ \\t]*\\r?\\n[\\s\\S]*?(?:\\r?\\n'@|$)"), c: "str" },
      { re: re('"(?:`[\\s\\S]|""|[^"`])*"?'), c: "str" }, { re: re("'(?:''|[^'])*'?"), c: "str" },
      { re: re("\\$(?:\\{[^}\\n]*\\}?|[A-Za-z_?^$][\\w]*(?::\\w+)?)"), c: "var" },
      { re: re("\\[[A-Za-z][\\w.]*(?:\\[\\])?(?:,[ ]?[A-Za-z][\\w.]*)*\\]"), c: "ty" },
      { re: re("-[A-Za-z]\\w*"), c: (m) => (OP_PS.has(m[0].slice(1).toLowerCase()) ? "kw" : "flag") }, num,
      { re: re("[A-Za-z_][\\w]*(?:-[A-Za-z]\\w*)*"), c: (m) => {
        const w = m[0];
        if (KW_PS.has(w.toLowerCase())) return "kw";
        return /^[A-Z][a-z]+-\w+/.test(w) ? "fn" : "";
      } }],
    md: [{ re: re("^#{1,6}[ \\t][^\\n]*", "m"), c: "kw" }, { re: re("^(?:`{3,}|~{3,})[^\\n]*", "m"), c: "com" }, { re: re("^(?:-{3,}|\\*{3,})[ \\t]*$", "m"), c: "com" },
      { re: re("^[ \\t]*\\|?[ \\t]*:?-{2,}:?[ \\t]*(?:\\|[ \\t]*:?-{2,}:?[ \\t]*)*\\|?[ \\t]*$", "m"), c: "com" }, { re: re("^>[^\\n]*", "m"), c: "com" },
      { re: re("^[ \\t]*(?:[-*+]|\\d+[.)])[ \\t]", "m"), c: "kw" }, { re: re("\\*\\*[^*\\n]+\\*\\*|__[^_\\n]+__"), c: "ty" }, { re: re("`[^`\\n]*`?"), c: "str" },
      { re: re("!?\\[[^\\]\\n]*\\]\\([^)\\n]*\\)"), c: "fn" }, WS, { re: re("[A-Za-z0-9\\u0080-\\uffff]+"), c: "" }],
  };
  function cssRules() {
    const stack = [];            // one entry per open "{": "decl" (properties) or "rules" (selectors inside @media and the like)
    let pendingRules = false, paren = 0;
    const decl = () => stack.length > 0 && stack[stack.length - 1] === "decl";
    return [WS, cBlock, dq, sq,
      { re: re("\\{"), c: () => { stack.push(pendingRules ? "rules" : "decl"); pendingRules = false; return ""; } },
      { re: re("\\}"), c: () => { stack.pop(); return ""; } },
      { re: re(";"), c: () => { pendingRules = false; return ""; } },
      { re: re("\\("), c: () => { paren++; return ""; } }, { re: re("\\)"), c: () => { paren = Math.max(0, paren - 1); return ""; } },
      { re: re("@[\\w-]+"), c: (m) => { pendingRules = /^@(?:media|supports|layer|container|document|scope|starting-style|keyframes|-webkit-keyframes)$/.test(m[0]); return "kw"; } },
      { re: re("!important\\b"), c: "kw" },
      { re: re("#[0-9a-fA-F]{3,8}\\b"), c: () => (decl() ? "num" : "ty") },
      { re: re("-?(?:\\d+\\.?\\d*|\\.\\d+)(?:%|[a-zA-Z]+)?"), c: () => (decl() || paren ? "num" : "") },
      { re: re("\\.[A-Za-z_][\\w-]*"), c: () => (decl() ? "" : "ty") },
      { re: re(":{1,2}[A-Za-z-]+"), c: () => (decl() || paren ? "" : "fn") },
      { re: re("-?[A-Za-z_][\\w-]*"), c: (m, code, i) => {
        const after = code.slice(i + m[0].length, i + m[0].length + 40);
        if (/^\s*\(/.test(after)) return "fn";
        if ((decl() || paren) && /^\s*:(?!:)/.test(after)) return "key";
        return decl() || paren ? "" : "ty";
      } }];
  }
  function lex(code, rules) {
    const out = [];
    let i = 0, plain = "";
    const n = code.length;
    const put = (c, s) => {
      if (!CLASSES.has(c)) c = "";
      const last = out[out.length - 1];
      if (last && last.c === c) last.s += s; else out.push({ c, s });
    };
    while (i < n) {
      let hit = false;
      for (const r of rules) {
        if (r.multi) {
          const x = r.multi(code, i);
          if (!x) continue;
          if (plain) { put("", plain); plain = ""; }
          for (const t of x.toks) put(t.c, t.s);
          i += x.n; hit = true; break;
        }
        r.re.lastIndex = i;
        const m = r.re.exec(code);
        if (m && m[0].length) {
          const c = typeof r.c === "function" ? r.c(m, code, i) : r.c;
          if (c === null) continue;
          if (plain) { put("", plain); plain = ""; }
          put(c, m[0]);
          i += m[0].length; hit = true; break;
        }
      }
      if (!hit) { plain += code[i]; i++; }
    }
    if (plain) put("", plain);
    return out;
  }
  function lexHtml(code) {
    const out = [];
    const put = (c, s) => { if (!s) return; const last = out[out.length - 1]; if (last && last.c === c) last.s += s; else out.push({ c, s }); };
    const n = code.length;
    const at = (r, i) => { r.lastIndex = i; return r.exec(code); };
    const reDoc = /<![A-Za-z][^>\n]*>?/y, reTag = /<\/?[A-Za-z][\w:.-]*/y, reWs = /\s+/y, reEnd = /\/?>/y, reVal = /"[^"]*"?|'[^']*'?/y, reAttr = /[^\s=/>"']+/y, reUnq = /[^\s>"']+/y;
    let i = 0;
    while (i < n) {
      const j = code.indexOf("<", i);
      if (j < 0) { put("", code.slice(i)); break; }
      put("", code.slice(i, j)); i = j;
      if (code.startsWith("<!--", i)) { const e = code.indexOf("-->", i + 4); const end = e < 0 ? n : e + 3; put("com", code.slice(i, end)); i = end; continue; }
      let m = at(reDoc, i);
      if (m) { put("kw", m[0]); i += m[0].length; continue; }
      m = at(reTag, i);
      if (!m) { put("", "<"); i++; continue; }
      put("tag", m[0]); i += m[0].length;
      const closing = m[0][1] === "/", name = m[0].replace(/^<\/?/, "").toLowerCase();
      let selfClosed = false;
      while (i < n) {
        let a;
        if ((a = at(reWs, i))) { put("", a[0]); i += a[0].length; continue; }
        if ((a = at(reEnd, i))) { put("tag", a[0]); i += a[0].length; selfClosed = a[0] === "/>"; break; }
        if ((a = at(reVal, i))) { put("str", a[0]); i += a[0].length; continue; }
        if (code[i] === "=") { put("", "="); i++; const u = at(reUnq, i); if (u) { put("str", u[0]); i += u[0].length; } continue; }
        if ((a = at(reAttr, i))) { put("key", a[0]); i += a[0].length; continue; }
        put("", code[i]); i++;
      }
      if (!closing && !selfClosed && (name === "script" || name === "style")) {
        const k = code.slice(i).search(new RegExp("</" + name, "i"));
        const inner = k < 0 ? code.slice(i) : code.slice(i, i + k);
        for (const t of lex(inner, name === "script" ? RULES.js : cssRules())) put(t.c, t.s);
        i += inner.length;
      }
    }
    return out;
  }
  const ALIAS = {
    js: "js", javascript: "js", mjs: "js", cjs: "js", jsx: "js", node: "js", nodejs: "js", ts: "ts", typescript: "ts", tsx: "ts",
    json: "json", jsonc: "json", json5: "json", jsonl: "json", go: "go", golang: "go", rust: "rust", rs: "rust", python: "python", py: "python", python3: "python",
    java: "java", php: "php", html: "html", htm: "html", xml: "html", svg: "html", css: "css", scss: "css",
    kotlin: "kotlin", kt: "kotlin", kts: "kotlin", c: "c", h: "c", cpp: "cpp", "c++": "cpp", cc: "cpp", cxx: "cpp", hpp: "cpp", hh: "cpp", hxx: "cpp", cplusplus: "cpp",
    csharp: "csharp", cs: "csharp", "c#": "csharp", sql: "sql", mysql: "sql", postgresql: "sql", postgres: "sql", pgsql: "sql", psql: "sql", sqlite: "sql", plsql: "sql", tsql: "sql",
    yaml: "yaml", yml: "yaml", toml: "toml", dockerfile: "dockerfile", docker: "dockerfile", containerfile: "dockerfile",
    powershell: "powershell", ps1: "powershell", pwsh: "powershell", ps: "powershell", psm1: "powershell",
    curl: "shell", sh: "shell", bash: "shell", zsh: "shell", shell: "shell", console: "shell", md: "md", markdown: "md",
  };
  // when the model gave no language: a few cheap, safe guesses
  function guess(code) {
    const t = code.trimStart();
    if (/^\{\s*"[^"\n]*"\s*:/.test(t) || /^\[\s*[[{"\d]/.test(t)) return "json";
    if (/^<\?php/.test(t)) return "php";
    if (/^<(!doctype|html|head|body|div|span|svg|\?xml)/i.test(t)) return "html";
    if (/^(\$ )?(curl|wget|git|npm|pip|docker|cargo|sudo)\b/.test(t)) return "shell";
    if (/^package\s+\w+\s*\n/.test(t)) return "go";
    if (/^#include\s*[<"]/.test(t)) return "cpp";
    if (/^FROM\s+[\w.\/:@${}-]+(?:\s+AS\s+\w+)?\s*\n/.test(t)) return "dockerfile";
    if (/^(use std|fn main|pub fn|#!\[)/.test(t)) return "rust";
    if (/^(def \w+\(|from \w+ import |import \w+\n)/.test(t)) return "python";
    return null;
  }
  // -> [{c, s}] (c = "" for plain text) or null when the language is not known / the text is too long
  function highlight(lang, code) {
    code = String(code);
    if (code.length > MAX_HL) return null;
    const key = String(lang || "").toLowerCase().replace(/^language-/, "");
    const l = key ? ALIAS[key] : guess(code);
    if (!l) return null;
    if (l === "html") return lexHtml(code);
    if (l === "css") return lex(code, cssRules());
    return lex(code, RULES[l]);
  }

  // ---------------------------------------------------------------- drawing (only through h)
  function inl(h, nodes) {
    return nodes.map((n) => {
      if (n.k === "t") return n.s;
      if (n.k === "code") return h("code", { class: "ic" }, n.s);
      if (n.k === "b") return h("strong", {}, ...inl(h, n.c));
      if (n.k === "i") return h("em", {}, ...inl(h, n.c));
      if (n.k === "del") return h("del", {}, ...inl(h, n.c));
      return "";
    });
  }
  // the pieces of a code block: plain strings and <span class="tk-..."> (class names come from a fixed list, never from the text)
  function codeKids(h, b) {
    const toks = highlight(b.lang, b.s);
    if (!toks) return [b.s];
    return toks.map((t) => (t.c ? h("span", { class: "tk-" + t.c }, t.s) : t.s));
  }
  function blockEl(h, b, ctx) {
    switch (b.k) {
      case "code": {
        const label = b.lang || ctx.t("md_code");
        const btn = h("button", { type: "button", class: "mdbtn", "aria-label": ctx.t("md_copy_code") }, ctx.t("md_copy"));
        btn.onclick = () => ctx.copy(b.s, btn, "md_copy");
        return h("div", { class: "codebox" + (b.open ? " open" : "") },
          h("div", { class: "codehead" }, h("span", { class: "codelang" }, label), btn),
          h("pre", { class: "code", tabindex: "0", role: "group", "aria-label": label }, h("code", {}, ...codeKids(h, b))));
      }
      case "h": return h("div", { class: "mdh mdh" + b.level, role: "heading", "aria-level": String(Math.min(6, b.level + 2)) }, ...inl(h, b.c));
      case "p": return h("p", { class: "mdp" }, ...inl(h, b.c));
      case "hr": return h("hr", { class: "mdhr" });
      case "quote": return h("blockquote", { class: "mdq" }, ...b.blocks.map((x) => blockEl(h, x, ctx)));
      case "list": {
        const lis = b.items.map((it) => h("li", {}, ...inl(h, it.c), ...it.kids.map((x) => blockEl(h, x, ctx))));
        return b.ordered ? h("ol", Object.assign({ class: "mdl" }, b.start !== 1 ? { start: String(b.start) } : {}), ...lis) : h("ul", { class: "mdl" }, ...lis);
      }
      case "table": {
        const cell = (tag, c, i, extra) => h(tag, Object.assign({}, b.align[i] ? { style: "text-align:" + b.align[i] } : {}, extra), ...inl(h, c));
        return h("div", { class: "mdtable", tabindex: "0", role: "group", "aria-label": ctx.t("md_table") },
          h("table", {}, h("thead", {}, h("tr", {}, ...b.head.map((c, i) => cell("th", c, i, { scope: "col" })))),
            h("tbody", {}, ...b.rows.map((r) => h("tr", {}, ...r.map((c, i) => cell("td", c, i, {})))))));
      }
      default: return h("div", {});
    }
  }
  // Draws `text` into `box` (an element). Pieces whose key did not change keep their DOM element.
  function renderRich(box, text, ctx, h) {
    const us = units(text);
    const st = box._md || (box._md = { keys: [], els: [] });
    for (let i = 0; i < us.length; i++) {
      if (st.keys[i] === us[i].key) continue;
      const el = blockEl(h, us[i].b, ctx);
      if (st.els[i]) box.replaceChild(el, st.els[i]); else box.append(el);
      st.els[i] = el; st.keys[i] = us[i].key;
    }
    while (st.els.length > us.length) { box.removeChild(st.els.pop()); st.keys.pop(); }
  }

  const api = { splitFences, inline, parseBlocks, units, highlight, blockEl, renderRich };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BuritiMd = api;
})(typeof window !== "undefined" ? window : globalThis);
