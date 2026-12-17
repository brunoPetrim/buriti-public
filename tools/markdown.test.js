// Tests of web/markdown.js (D213): the chat message renderer. Run: node --test tools/markdown.test.js
// The drawing layer is tested with a fake `h` that records what would be built, so no browser is needed. The one rule that matters
// most is the last group: text from a model is NEVER turned into HTML, only into text nodes of the few elements the renderer owns.
const test = require("node:test");
const assert = require("node:assert");
const md = require("../web/markdown.js");

// ---- a fake DOM: elements are plain objects; strings stay strings (text nodes)
function fakeH(tag, props = {}, ...kids) {
  const e = { tag, props, kids: kids.flat().filter((k) => k != null && k !== false), append(x) { this.kids.push(x); }, replaceChild(n, o) { this.kids[this.kids.indexOf(o)] = n; }, removeChild(o) { this.kids.splice(this.kids.indexOf(o), 1); } };
  return e;
}
const ctx = { t: (k) => k, copy: () => {} };
function draw(text) { const box = fakeH("div"); md.renderRich(box, text, ctx, fakeH); return box; }
function tags(el, set = new Set()) { if (typeof el === "string") return set; set.add(el.tag); el.kids.forEach((k) => tags(k, set)); return set; }
function strings(el, out = []) { if (typeof el === "string") { out.push(el); return out; } el.kids.forEach((k) => strings(k, out)); return out; }
const text = (el) => strings(el).join("");

// ---- the case that started this: an answer that is a markdown document inside a code fence
const SAMPLE = [
  "```markdown", "## A) O que falta", "", "| Prioridade | Item |", "|---|---|", "| 1 | API |", "", "---", "```",
  "```", "Buriti Code", "```", "",
  "```markdown", "## A) O que falta", "", "| Prioridade | Item |",
].join("\n");

test("a fenced block keeps its language and its lines; a bare fence has no language", () => {
  const segs = md.splitFences(SAMPLE);
  const code = segs.filter((s) => s.t === "code");
  assert.strictEqual(code.length, 3);
  assert.strictEqual(code[0].lang, "markdown");
  assert.strictEqual(code[0].s, "## A) O que falta\n\n| Prioridade | Item |\n|---|---|\n| 1 | API |\n\n---");
  assert.strictEqual(code[0].open, false);
  assert.strictEqual(code[1].lang, "");
  assert.strictEqual(code[1].s, "Buriti Code");
});

test("a block still open at the end of the text (streaming) is code and is marked open", () => {
  const code = md.splitFences(SAMPLE).filter((s) => s.t === "code");
  assert.strictEqual(code[2].open, true);
  assert.ok(code[2].s.includes("| Prioridade | Item |"));
  const only = md.splitFences("text before\n```js\nlet a = 1;");
  assert.deepStrictEqual(only.map((s) => s.t + ":" + (s.open ? "open" : "")), ["text:", "code:open"]);
});

test("a longer outer fence holds shorter fences; a tilde fence works; ``` inside a line is not a fence", () => {
  const nested = md.splitFences("````markdown\n```js\nx\n```\n````\nafter");
  assert.strictEqual(nested[0].t, "code");
  assert.strictEqual(nested[0].s, "```js\nx\n```");
  assert.strictEqual(nested[1].s, "after");
  assert.strictEqual(md.splitFences("~~~py\nprint(1)\n~~~")[0].lang, "py");
  assert.strictEqual(md.splitFences("use ```code``` here").length, 1);
  assert.strictEqual(md.splitFences("use ```code``` here")[0].t, "text");
  // a fence that is closed by the wrong character or a shorter run stays open
  assert.strictEqual(md.splitFences("```\na\n~~~\n``").pop().open, true);
});

test("the original text is not lost: every line of the input is in some piece", () => {
  const input = "intro\n```js\nconst a = 1;\n```\noutro\n";
  const joined = md.splitFences(input).map((s) => s.s).join("\n");
  for (const line of ["intro", "const a = 1;", "outro"]) assert.ok(joined.includes(line));
});

// ---- blocks
test("headings, rules, paragraphs and quotes", () => {
  const b = md.parseBlocks("# Title\n\nsome *text*\nsecond line\n\n---\n\n> quoted\n> more");
  assert.deepStrictEqual(b.map((x) => x.k), ["h", "p", "hr", "quote"]);
  assert.strictEqual(b[0].level, 1);
  assert.strictEqual(b[3].blocks[0].k, "p");
});

test("a table has a header, alignments and rows padded to the header width", () => {
  const [t] = md.parseBlocks("| a | b | c |\n|:--|:-:|--:|\n| 1 | 2 |\n| `x|y` | 5 | 6 |");
  assert.strictEqual(t.k, "table");
  assert.deepStrictEqual(t.align, ["left", "center", "right"]);
  assert.strictEqual(t.head.length, 3);
  assert.strictEqual(t.rows.length, 2);
  assert.strictEqual(t.rows[0].length, 3);
  assert.strictEqual(t.rows[1][0][0].k, "code"); // a pipe inside backticks does not split the cell
});

test("a separator row without the header's pipes is not a table", () => {
  const b = md.parseBlocks("just text\n---");
  assert.deepStrictEqual(b.map((x) => x.k), ["p", "hr"]);
});

test("lists: bullets, numbers with a start, nesting, continuation lines", () => {
  const [ul] = md.parseBlocks("- one\n- two\n  - nested a\n  - nested b\n- three\n  continued");
  assert.strictEqual(ul.ordered, false);
  assert.strictEqual(ul.items.length, 3);
  assert.strictEqual(ul.items[1].kids[0].items.length, 2);
  assert.ok(ul.items[2].c.some((n) => n.s && n.s.includes("continued")));
  const [ol] = md.parseBlocks("3. c\n4. d");
  assert.strictEqual(ol.ordered, true);
  assert.strictEqual(ol.start, 3);
  assert.strictEqual(md.parseBlocks("1.5 apples").map((x) => x.k)[0], "p");
});

// ---- inline
test("inline: code, bold, italic, strike, escapes", () => {
  const k = (s) => md.inline(s).map((n) => n.k).join(",");
  assert.strictEqual(k("a `b` c"), "t,code,t");
  assert.strictEqual(k("**bold** and *it*"), "b,t,i");
  assert.strictEqual(k("~~gone~~"), "del");
  assert.strictEqual(k("snake_case_word and 2 * 3 * 4"), "t");
  assert.strictEqual(k("\\*not italic\\*"), "t");
  assert.strictEqual(md.inline("``a ` b``")[0].s, "a ` b");
  assert.strictEqual(k("**unclosed"), "t"); // while streaming the marker is simply text
});

test("a markdown link becomes plain text with the address; other schemes stay literal", () => {
  const plain = (s) => md.inline(s).map((n) => (n.k === "t" ? n.s : "")).join("");
  assert.strictEqual(plain("see [the docs](https://example.com/a?b=1) now"), "see the docs (https://example.com/a?b=1) now");
  assert.strictEqual(plain("[x](javascript:alert(1))"), "[x](javascript:alert(1))");
  assert.strictEqual(md.inline("![img](https://e.com/a.png)").some((n) => n.k === "a" || n.k === "img"), false);
});

// ---- drawing and safety
test("the drawn tree uses only the elements the renderer owns", () => {
  const box = draw("# T\n\npara **b** `c`\n\n- a\n- b\n\n| h |\n|---|\n| v |\n\n> q\n\n---\n\n```js\nx\n```");
  const allowed = new Set(["div", "p", "strong", "code", "ul", "li", "ol", "table", "thead", "tbody", "tr", "th", "td", "blockquote", "hr", "pre", "span", "button", "em", "del"]);
  for (const tg of tags(box)) assert.ok(allowed.has(tg), "unexpected element: " + tg);
});

test("HTML, scripts and event handlers in the text stay text and never become elements or attributes", () => {
  const evil = [
    "<img src=x onerror=alert(1)> and <script>alert(1)</script>",
    "[click](javascript:alert(1)) <a href=\"https://x\">x</a>",
    "```html\n<script>alert(2)</script><iframe src=//x></iframe>\n```",
    "| <b>h</b> |\n|---|\n| <svg onload=alert(3)> |",
    "# <style>*{display:none}</style>",
    "- <object data=x>\n> <embed src=x>",
  ].join("\n\n");
  const box = draw(evil);
  const seen = tags(box);
  for (const bad of ["img", "script", "a", "iframe", "svg", "style", "object", "embed", "b", "html"]) assert.ok(!seen.has(bad), "element created from text: " + bad);
  const all = text(box);
  assert.ok(all.includes("<img src=x onerror=alert(1)>"));
  assert.ok(all.includes("<script>alert(1)</script>"));
  assert.ok(all.includes("<script>alert(2)</script><iframe src=//x></iframe>"));
  // no attribute named on*, href or src was ever set
  (function walk(e) { if (typeof e === "string") return; for (const k of Object.keys(e.props)) assert.ok(!/^on|^href$|^src$/i.test(k), "attribute " + k); e.kids.forEach(walk); })(box);
});

test("a code box has the language, a copy button and the code as ONE text node", () => {
  const box = draw("```text\nprint('<b>')\n```");   // a language with no highlighter: the code is one plain text node
  const cb = box.kids[0];
  assert.strictEqual(cb.props.class, "codebox");
  const head = cb.kids[0], pre = cb.kids[1];
  assert.strictEqual(head.kids[0].kids[0], "text");
  assert.strictEqual(head.kids[1].tag, "button");
  assert.strictEqual(head.kids[1].props.type, "button");
  assert.strictEqual(pre.kids[0].kids[0], "print('<b>')");
  assert.strictEqual(pre.props.tabindex, "0");
});

test("while an answer streams, the finished pieces keep their DOM element and only the last one is rebuilt", () => {
  const box = fakeH("div");
  md.renderRich(box, "first paragraph\n\n```js\nlet a", ctx, fakeH);
  const [p1, code1] = box.kids;
  md.renderRich(box, "first paragraph\n\n```js\nlet a = 1;\nlet b", ctx, fakeH);
  assert.strictEqual(box.kids[0], p1);          // untouched
  assert.notStrictEqual(box.kids[1], code1);    // the open block grew
  md.renderRich(box, "first paragraph\n\n```js\nlet a = 1;\nlet b = 2;\n```\n\nafter", ctx, fakeH);
  assert.strictEqual(box.kids[0], p1);
  assert.strictEqual(box.kids.length, 3);
  md.renderRich(box, "short", ctx, fakeH);       // the text can also get shorter (a new answer in the same box)
  assert.strictEqual(box.kids.length, 1);
});

test("garbage never throws or hangs, and a very long answer is parsed in well under a second", () => {
  const alphabet = ["*", "_", "`", "~", "[", "]", "(", ")", "|", "-", "#", ">", "\n", " ", "a", "1.", "\\", "```", "http://x", "**", "~~", "\t"];
  let seed = 7;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
  for (let n = 0; n < 1500; n++) {
    let s = "";
    for (let i = 0, len = rnd() % 60; i < len; i++) s += alphabet[rnd() % alphabet.length];
    const box = draw(s);
    assert.ok(Array.isArray(box.kids));
  }
  const big = ("## Heading\n\nSome *text* with `code` and **bold**.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- item\n- item\n\n```js\nconst x = 1;\n```\n\n").repeat(1500);
  const t0 = Date.now();
  draw(big);
  assert.ok(Date.now() - t0 < 1500, "took " + (Date.now() - t0) + " ms for " + big.length + " characters");
});

// ================================================================= syntax highlighting (D213)
const hl = (lang, code) => md.highlight(lang, code);
const cls = (lang, code) => hl(lang, code).filter((t) => t.c).map((t) => t.c + ":" + t.s);
const has = (lang, code, c, s) => assert.ok(hl(lang, code).some((t) => t.c === c && t.s === s), `${lang}: expected ${c}:${JSON.stringify(s)} in ${JSON.stringify(cls(lang, code))}`);
const SAMPLES = {
  js: 'const x = "a"; // note\nfunction go(a) { return `t ${a}` + 0x1f; }\nclass Foo extends Bar {}',
  ts: 'interface User { id: number; name: string }\nexport async function f(u: User): Promise<void> { await g(u); }',
  json: '{"name": "buriti", "ok": true, "n": -1.5e3, "list": [null, "x"]}',
  go: 'package main\nimport "fmt"\nfunc main() {\n\tvar s string = `raw`\n\tfmt.Println(s, 42) // hi\n}',
  rust: "use std::fmt;\nfn main<'a>(x: &'a str) -> Option<u8> {\n    println!(\"{}\", x); // c\n    let c = 'z';\n    None\n}\n#[derive(Debug)] struct P;",
  python: '@app.route("/")\ndef hello(name: str = "x"):\n    """doc"""\n    return f"hi {name}" # c\nclass Foo(Base): pass',
  java: '@Override\npublic class Main {\n  public static void main(String[] args) { int x = 10; System.out.println("hi"); } // c\n}',
  php: '<?php\n$name = "x";\nfunction hi($a) { echo "hello $a"; } // c\n?>',
  html: '<!DOCTYPE html>\n<html lang="en"><head><style>body { color: #fff; margin: 0 }</style></head>\n<body><!-- c --><a href="x" class=y>t</a><script>const a = 1;</script></body></html>',
  css: '/* c */\n@media (max-width: 600px) { .box:hover > a { color: #fff; margin: 0 auto !important; width: 10px } }\nbody { background: url("x.png"); }',
  shell: 'curl -X POST https://api.example.com/v1/chat -H "Authorization: Bearer $KEY" -d \'{"a":1}\' # c\nsudo apt install foo | grep bar && echo $HOME',
  md: '# Title\n\n- item **bold** and `code`\n| a | b |\n|---|---|\n> quote\n[link](http://x)\n---',
};

test("every language keeps the text exactly: the pieces join back to the original", () => {
  for (const [lang, code] of Object.entries(SAMPLES)) assert.strictEqual(hl(lang, code).map((t) => t.s).join(""), code, lang);
});

test("JavaScript and TypeScript: keywords, strings, numbers, comments, functions, types", () => {
  has("js", SAMPLES.js, "kw", "const"); has("js", SAMPLES.js, "str", '"a"'); has("js", SAMPLES.js, "com", "// note"); has("js", SAMPLES.js, "num", "0x1f");
  has("js", SAMPLES.js, "kw", "function"); has("js", SAMPLES.js, "ty", "Foo"); has("js", SAMPLES.js, "kw", "extends"); has("js", SAMPLES.js, "str", "`t "); has("js", SAMPLES.js, "var", "${"); // template literal: text, then the marked ${ } around the code (A18)
  has("javascript", "go(1)", "fn", "go");
  has("ts", SAMPLES.ts, "kw", "interface"); has("ts", SAMPLES.ts, "ty", "number"); has("ts", SAMPLES.ts, "ty", "string"); has("typescript", SAMPLES.ts, "kw", "async");
});

test("JSON: keys are told apart from values", () => {
  has("json", SAMPLES.json, "key", '"name"'); has("json", SAMPLES.json, "str", '"buriti"'); has("json", SAMPLES.json, "kw", "true");
  has("json", SAMPLES.json, "kw", "null"); has("json", SAMPLES.json, "num", "-1.5e3"); has("json", SAMPLES.json, "key", '"list"');
});

test("Go, Rust, Python, Java, PHP", () => {
  has("go", SAMPLES.go, "kw", "package"); has("go", SAMPLES.go, "kw", "func"); has("go", SAMPLES.go, "ty", "string"); has("go", SAMPLES.go, "str", "`raw`"); has("go", SAMPLES.go, "com", "// hi"); has("golang", SAMPLES.go, "fn", "Println");
  has("rust", SAMPLES.rust, "kw", "fn"); has("rust", SAMPLES.rust, "ty", "'a"); has("rust", SAMPLES.rust, "fn", "println!"); has("rust", SAMPLES.rust, "ty", "Option"); has("rs", SAMPLES.rust, "str", "'z'"); has("rust", SAMPLES.rust, "fn", "#[derive(Debug)]");
  has("python", SAMPLES.python, "kw", "def"); has("python", SAMPLES.python, "fn", '@app.route'); has("python", SAMPLES.python, "str", '"""doc"""'); has("py", SAMPLES.python, "str", 'f"hi {name}"'); has("python", SAMPLES.python, "com", "# c"); has("python", SAMPLES.python, "ty", "Base"); has("python", SAMPLES.python, "kw", "class");
  has("java", SAMPLES.java, "fn", "@Override"); has("java", SAMPLES.java, "kw", "public"); has("java", SAMPLES.java, "kw", "static"); has("java", SAMPLES.java, "num", "10"); has("java", SAMPLES.java, "ty", "String");
  has("php", SAMPLES.php, "kw", "<?php"); has("php", SAMPLES.php, "var", "$name"); has("php", SAMPLES.php, "kw", "function"); has("php", SAMPLES.php, "kw", "echo"); has("php", SAMPLES.php, "kw", "?>");
});

test("HTML: tags, attributes, values, comments, and the script and style inside it", () => {
  has("html", SAMPLES.html, "kw", "<!DOCTYPE html>"); has("html", SAMPLES.html, "tag", "<html"); has("html", SAMPLES.html, "key", "lang"); has("html", SAMPLES.html, "str", '"en"');
  has("html", SAMPLES.html, "com", "<!-- c -->"); has("html", SAMPLES.html, "key", "class"); has("html", SAMPLES.html, "str", "y");
  has("html", SAMPLES.html, "kw", "const");   // inside <script>
  has("html", SAMPLES.html, "num", "#fff");   // inside <style>
  has("html", SAMPLES.html, "key", "color");
  assert.ok(hl("xml", "<a/>").some((t) => t.c === "tag"));
});

test("CSS: selectors, properties, values, at-rules", () => {
  has("css", SAMPLES.css, "com", "/* c */"); has("css", SAMPLES.css, "kw", "@media"); has("css", SAMPLES.css, "key", "color"); has("css", SAMPLES.css, "num", "#fff");
  has("css", SAMPLES.css, "num", "10px"); has("css", SAMPLES.css, "kw", "!important"); has("css", SAMPLES.css, "ty", ".box"); has("css", SAMPLES.css, "fn", ":hover"); has("css", SAMPLES.css, "fn", "url"); has("css", SAMPLES.css, "ty", "body");
});

test("shell and curl: command, flags, URL, variables, strings, HTTP verbs, comments", () => {
  has("curl", SAMPLES.shell, "fn", "curl"); has("shell", SAMPLES.shell, "flag", "-X"); has("bash", SAMPLES.shell, "kw", "POST"); has("sh", SAMPLES.shell, "str", "https://api.example.com/v1/chat");
  has("shell", SAMPLES.shell, "flag", "-H"); has("shell", SAMPLES.shell, "var", "$HOME"); has("shell", SAMPLES.shell, "com", "# c"); has("shell", SAMPLES.shell, "kw", "sudo"); has("shell", SAMPLES.shell, "fn", "grep");
  has("shell", SAMPLES.shell, "str", "'{\"a\":1}'");
});

test("markdown inside a code block: headings, lists, tables, bold, code, links, quotes", () => {
  has("markdown", SAMPLES.md, "kw", "# Title"); has("md", SAMPLES.md, "ty", "**bold**"); has("md", SAMPLES.md, "str", "`code`"); has("md", SAMPLES.md, "fn", "[link](http://x)");
  has("md", SAMPLES.md, "com", "|---|---|"); has("md", SAMPLES.md, "com", "> quote"); has("md", SAMPLES.md, "com", "---");
});

test("language names are case-insensitive, the language- prefix is accepted, unknown languages are plain", () => {
  assert.ok(hl("JSON", '{"a":1}').some((t) => t.c === "key"));
  assert.ok(hl("language-python", "def f(): pass").some((t) => t.c === "kw"));
  assert.strictEqual(hl("brainfuck", "+++"), null);
  assert.strictEqual(hl("js", "x".repeat(40001)), null);   // too long: plain
});

test("with no language given, a few safe guesses: JSON, HTML, PHP, curl", () => {
  assert.ok(hl("", '{"a": 1}').some((t) => t.c === "key"));
  assert.ok(hl("", "<div class=a>x</div>").some((t) => t.c === "tag"));
  assert.ok(hl("", "<?php echo 1;").some((t) => t.c === "kw"));
  assert.ok(hl("", "curl -s https://x").some((t) => t.c === "flag"));
  assert.strictEqual(hl("", "Buriti Code"), null);     // ordinary words stay plain
  assert.strictEqual(hl("", "just a sentence."), null);
});

test("highlighting never changes a character, throws or hangs on random text, in every language", () => {
  const langs = ["js", "ts", "json", "go", "rust", "python", "java", "php", "html", "css", "shell", "md"];
  const alphabet = ['"', "'", "`", "/", "*", "\\", "\n", " ", "{", "}", "<", ">", "!", "-", "#", "$", "@", "(", ")", "a", "B", "9", ".", ":", "=", "<!--", "</script", "<script>", "/*", "```", "r#\"", "\t", "é"];
  let seed = 11;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
  for (let n = 0; n < 400; n++) {
    let s = "";
    for (let i = 0, len = rnd() % 80; i < len; i++) s += alphabet[rnd() % alphabet.length];
    for (const l of langs) assert.strictEqual(hl(l, s).map((t) => t.s).join(""), s, l + " " + JSON.stringify(s));
  }
});

test("highlighting a large block is fast", () => {
  for (const [l, c] of Object.entries(SAMPLES)) {
    const big = (c + "\n").repeat(Math.ceil(39000 / (c.length + 1)));
    const t0 = Date.now();
    hl(l, big.slice(0, 39990));
    assert.ok(Date.now() - t0 < 1500, l + " took " + (Date.now() - t0) + " ms");
  }
});

test("only classes from the fixed list are ever produced, and the drawn code block has only spans and text", () => {
  const ok = new Set(["com", "kw", "str", "num", "ty", "fn", "key", "tag", "var", "flag", ""]);
  for (const [l, c] of Object.entries(SAMPLES)) for (const t of hl(l, c)) assert.ok(ok.has(t.c), l + " class " + t.c);
  const box = draw("```js\nconst a = '<img src=x onerror=1>'; // <script>\n```");
  const pre = box.kids[0].kids[1];
  const allowed = new Set(["code", "span"]);
  (function walk(e) { if (typeof e === "string") return; if (e !== pre) assert.ok(allowed.has(e.tag), e.tag); for (const k of Object.keys(e.props)) assert.ok(!/^on/i.test(k)); e.kids.forEach(walk); })(pre);
  assert.ok(text(pre).includes("<img src=x onerror=1>"));
  const spans = []; (function w(e) { if (typeof e === "string") return; if (e.tag === "span") spans.push(e.props.class); e.kids.forEach(w); })(pre);
  assert.ok(spans.length > 0 && spans.every((c) => /^tk-(com|kw|str|num|ty|fn|key|tag|var|flag)$/.test(c)));
});

test("an unfinished block (streaming) is highlighted too: an open string, comment or template runs to the end", () => {
  assert.strictEqual(hl("js", 'let a = "abc').pop().c, "str");
  assert.strictEqual(hl("js", "/* open comment").pop().c, "com");
  assert.strictEqual(hl("js", "const t = `open").pop().c, "str");
  assert.ok(hl("html", '<a href="x').some((t) => t.c === "str"));
  assert.ok(hl("python", 'x = """open').some((t) => t.c === "str"));
});
