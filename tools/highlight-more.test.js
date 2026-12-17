// Tests of the A18 additions to the syntax colours of web/markdown.js: Kotlin, C, C++, C#, SQL, YAML, TOML, Dockerfile, PowerShell,
// plus template literals with ${} and regex literals in JavaScript/TypeScript. Run: node --test tools/highlight-more.test.js
// Pure functions only (no browser). Planted-bug checks at the end load a MUTATED copy of the source and require the checks to fail.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "markdown.js"), "utf8");
function load(src) { const m = { exports: {} }; new Function("module", src)(m); return m.exports; }
const md = load(SRC);

const mk = (api) => ({
  hl: (lang, code) => api.highlight(lang, code),
  has(lang, code, c, s) { const t = api.highlight(lang, code); assert.ok(t.some((x) => x.c === c && x.s === s), `${lang}: expected ${c}:${JSON.stringify(s)} in ${JSON.stringify(t.filter((x) => x.c).map((x) => x.c + ":" + x.s))}`); },
  hasNot(lang, code, c, s) { const t = api.highlight(lang, code); assert.ok(!t.some((x) => x.c === c && x.s === s), `${lang}: did not expect ${c}:${JSON.stringify(s)}`); },
});

const SAMPLES = {
  kotlin: '/* outer /* nested */ still comment */\n@Composable\nfun greet(name: String = "x"): Int {\n    val s = """raw "q" """\n    return 0x1F + 10L // end\n}\ndata class P(val a: Int)',
  c: '#include <stdio.h>\n#define N 10\nint main(void) {\n  char *s = "a // not a comment /* nor this */";\n  /* block */ unsigned long x = 0xFFul; // c\n  return 0;\n}',
  cpp: '#include "a.hpp"\ntemplate <typename T> class Box : public Base {\n  std::string s = R"(raw ")";\n  void f() const override { auto p = std::make_unique<int>(3); }\n};',
  csharp: 'using System;\n#region r\nnamespace A {\n  [Serializable] public class P { public string N { get; set; } = @"a ""q"" b"; var t = $"hi {N}"; /// doc\n  decimal d = 1.5m; }\n}',
  sql: "-- a comment\nSELECT u.id, COUNT(*) AS n FROM users u WHERE u.name = 'it''s -- not a comment' AND u.age >= 18 /* c */\nGROUP BY u.id ORDER BY n DESC LIMIT 10;\ncreate table t (id int primary key, \"Name\" varchar(20));",
  yaml: "# top\nname: buriti # trailing\nurl: http://x.y/z#frag\nlist:\n  - one\n  - key: \"v: w\"\n    n: 12\n    ok: true\nanchor: &a value\nref: *a\ntext: |\n  keep: as is\n",
  toml: '# c\ntitle = "TOML # not a comment"\n[server]\nhost = \'local\'\nport = 8_080\nenabled = true\ndate = 2026-12-17T10:00:00Z\n[[items]]\n"quoted key" = 1\na.b = 2.5e3\n',
  dockerfile: '# build stage\nFROM node:20 AS build\nENV A=1 B="two" C=${HOME}/x\nRUN apt-get update && apt-get install -y --no-install-recommends curl # not a comment\nCOPY --from=build /app /app\nCMD ["node", "$HOME/app.js"]\n',
  powershell: '# comment\n<# block\ncomment #>\nfunction Get-Thing {\n  param([string]$Name, [int]$Count = 3)\n  $env:PATH = "x"\n  Get-ChildItem -Path $Name -Recurse | Where-Object { $_.Length -gt 10 }\n  $h = @"\nhere $string\n"@\n}\nif ($a -eq \'it\'\'s\') { return }',
};

function checks(t) {
  const { has, hasNot, hl } = t;
  // Kotlin: nested block comments are ONE comment; annotation, raw string, suffixes
  has("kotlin", SAMPLES.kotlin, "com", "/* outer /* nested */ still comment */");
  has("kotlin", SAMPLES.kotlin, "kw", "fun"); has("kotlin", SAMPLES.kotlin, "kw", "val"); has("kotlin", SAMPLES.kotlin, "fn", "@Composable");
  has("kt", SAMPLES.kotlin, "ty", "String"); has("kotlin", SAMPLES.kotlin, "str", '"""raw "q" """'); has("kotlin", SAMPLES.kotlin, "num", "10L"); has("kotlin", SAMPLES.kotlin, "num", "0x1F");
  has("kotlin", SAMPLES.kotlin, "com", "// end"); has("kotlin", SAMPLES.kotlin, "kw", "data");
  // C: preprocessor, header, comment markers inside a string are NOT comments
  has("c", SAMPLES.c, "kw", "#include"); has("c", SAMPLES.c, "str", "<stdio.h>"); has("c", SAMPLES.c, "kw", "#define"); has("c", SAMPLES.c, "ty", "char");
  has("c", SAMPLES.c, "str", '"a // not a comment /* nor this */"'); has("c", SAMPLES.c, "com", "/* block */"); has("c", SAMPLES.c, "com", "// c");
  has("c", SAMPLES.c, "num", "0xFFul"); has("c", SAMPLES.c, "fn", "main"); has("h", "#include <a.h>", "str", "<a.h>");
  hasNot("c", "int a = 3; #x", "kw", "#x"); // a # that is not at the start of the line is not a directive
  hasNot("c", "if (a < b && c > d) {}", "str", "< b && c >"); // < > outside #include is no header
  // C++
  has("cpp", SAMPLES.cpp, "kw", "template"); has("cpp", SAMPLES.cpp, "kw", "class"); has("c++", SAMPLES.cpp, "kw", "override"); has("cpp", SAMPLES.cpp, "str", 'R"(raw ")"');
  has("cpp", SAMPLES.cpp, "ty", "string"); has("cpp", SAMPLES.cpp, "kw", "const"); has("cpp", SAMPLES.cpp, "str", '"a.hpp"');
  // C#
  has("csharp", SAMPLES.csharp, "kw", "using"); has("cs", SAMPLES.csharp, "kw", "namespace"); has("c#", SAMPLES.csharp, "str", '@"a ""q"" b"'); has("csharp", SAMPLES.csharp, "str", '$"hi {N}"');
  has("csharp", SAMPLES.csharp, "kw", "#region"); has("csharp", SAMPLES.csharp, "com", "/// doc"); has("csharp", SAMPLES.csharp, "ty", "decimal"); has("csharp", SAMPLES.csharp, "kw", "get");
  // SQL: case-insensitive keywords, -- comments, '' inside strings, quoted identifiers
  has("sql", SAMPLES.sql, "com", "-- a comment"); has("sql", SAMPLES.sql, "kw", "SELECT"); has("sql", SAMPLES.sql, "kw", "create"); has("sql", SAMPLES.sql, "kw", "FROM");
  has("sql", SAMPLES.sql, "str", "'it''s -- not a comment'"); has("sql", SAMPLES.sql, "fn", "COUNT"); has("sql", SAMPLES.sql, "com", "/* c */"); has("sql", SAMPLES.sql, "ty", "varchar");
  has("sql", SAMPLES.sql, "var", '"Name"'); has("postgres", SAMPLES.sql, "num", "18"); has("sql", SAMPLES.sql, "kw", "primary");
  hasNot("sql", "select a::int", "var", ":int"); // a cast is not a parameter
  // YAML
  has("yaml", SAMPLES.yaml, "com", "# top"); has("yaml", SAMPLES.yaml, "key", "name"); has("yml", SAMPLES.yaml, "com", "# trailing"); has("yaml", SAMPLES.yaml, "key", "list");
  has("yaml", SAMPLES.yaml, "key", "key"); has("yaml", SAMPLES.yaml, "str", '"v: w"'); has("yaml", SAMPLES.yaml, "num", "12"); has("yaml", SAMPLES.yaml, "kw", "true");
  has("yaml", SAMPLES.yaml, "var", "&a"); has("yaml", SAMPLES.yaml, "var", "*a"); has("yaml", SAMPLES.yaml, "kw", "|");
  hasNot("yaml", SAMPLES.yaml, "com", "#frag"); // # glued to a word is not a comment
  hasNot("yaml", SAMPLES.yaml, "key", "http"); // the colon of a URL is not a key
  // TOML
  has("toml", SAMPLES.toml, "com", "# c"); has("toml", SAMPLES.toml, "key", "title"); has("toml", SAMPLES.toml, "str", '"TOML # not a comment"'); has("toml", SAMPLES.toml, "ty", "[server]");
  has("toml", SAMPLES.toml, "ty", "[[items]]"); has("toml", SAMPLES.toml, "str", "'local'"); has("toml", SAMPLES.toml, "num", "8_080"); has("toml", SAMPLES.toml, "kw", "true");
  has("toml", SAMPLES.toml, "num", "2026-12-17T10:00:00Z"); has("toml", SAMPLES.toml, "key", '"quoted key"'); has("toml", SAMPLES.toml, "key", "a.b"); has("toml", SAMPLES.toml, "num", "2.5e3");
  // Dockerfile
  has("dockerfile", SAMPLES.dockerfile, "com", "# build stage"); has("dockerfile", SAMPLES.dockerfile, "kw", "FROM"); has("docker", SAMPLES.dockerfile, "kw", "AS"); has("dockerfile", SAMPLES.dockerfile, "kw", "RUN");
  has("dockerfile", SAMPLES.dockerfile, "kw", "ENV"); has("dockerfile", SAMPLES.dockerfile, "kw", "COPY"); has("dockerfile", SAMPLES.dockerfile, "kw", "CMD"); has("dockerfile", SAMPLES.dockerfile, "flag", "--from");
  has("dockerfile", SAMPLES.dockerfile, "flag", "-y"); has("dockerfile", SAMPLES.dockerfile, "var", "${HOME}"); has("dockerfile", SAMPLES.dockerfile, "str", '"two"');
  hasNot("dockerfile", SAMPLES.dockerfile, "kw", "update"); hasNot("dockerfile", "RUN echo run copy", "kw", "copy"); // an instruction word is a keyword only at the start of a line
  hasNot("dockerfile", "RUN echo hi # not a comment", "com", "# not a comment");
  // PowerShell
  has("powershell", SAMPLES.powershell, "com", "# comment"); has("ps1", SAMPLES.powershell, "com", "<# block\ncomment #>"); has("powershell", SAMPLES.powershell, "kw", "function");
  has("pwsh", SAMPLES.powershell, "fn", "Get-Thing"); has("powershell", SAMPLES.powershell, "fn", "Get-ChildItem"); has("powershell", SAMPLES.powershell, "var", "$Name"); has("powershell", SAMPLES.powershell, "var", "$env:PATH");
  has("powershell", SAMPLES.powershell, "flag", "-Path"); has("powershell", SAMPLES.powershell, "flag", "-Recurse"); has("powershell", SAMPLES.powershell, "kw", "-gt"); has("powershell", SAMPLES.powershell, "kw", "-eq");
  has("powershell", SAMPLES.powershell, "ty", "[string]"); has("powershell", SAMPLES.powershell, "var", "$_"); has("powershell", SAMPLES.powershell, "str", '@"\nhere $string\n"@'); has("powershell", SAMPLES.powershell, "str", "'it''s'");
  has("powershell", SAMPLES.powershell, "kw", "return");
  // JavaScript: template literal with ${} (the expression is lexed as code), nested templates, regex literals
  const T = "const m = `a ${x + f(1)} b ${`in ${y}`} c`;";
  has("js", T, "str", "`a "); has("js", T, "var", "${"); has("js", T, "fn", "f"); has("js", T, "num", "1"); has("js", T, "str", " c`"); has("js", T, "str", "`in "); has("js", T, "var", "}");
  has("ts", "const r = /ab+c\\/[/x]/gi.test(s);", "str", "/ab+c\\/[/x]/gi");
  has("js", "if (x) return /^a$/.test(y)", "str", "/^a$/")
}

test("A18 languages and JS literals: colours of the pieces", () => checks(mk(md)));

test("division is not a regex; a regex after return or an operator is", () => {
  const t = mk(md);
  t.hasNot("js", "x = a / b / c;", "str", "/ b /");
  t.hasNot("js", "n = (a + b) / 2 / 3;", "str", "/ 2 /");
  t.hasNot("js", "x = arr[0] / 2; y = z / 3;", "str", "/ 2; y = z /");
  t.has("js", "x = y.replace(/a b/g, 1)", "str", "/a b/g");
});

test("every new language keeps the text exactly and only uses the fixed class list", () => {
  const ok = new Set(["com", "kw", "str", "num", "ty", "fn", "key", "tag", "var", "flag", ""]);
  const more = { js: "const t = `a ${b + `${c}`} d`; const r = /x[/]y/g; // z", ts: "let a: number = /\\d+/.exec(`${s}`)" };
  for (const [lang, code] of Object.entries(Object.assign({}, SAMPLES, more))) {
    const toks = md.highlight(lang, code);
    assert.strictEqual(toks.map((x) => x.s).join(""), code, lang);
    for (const x of toks) assert.ok(ok.has(x.c), lang + " class " + x.c);
  }
});

test("random text never changes a character, throws or hangs in the new languages", () => {
  const langs = ["kotlin", "c", "cpp", "csharp", "sql", "yaml", "toml", "dockerfile", "powershell", "js", "ts", "rust"];
  const alphabet = ['"', "'", "`", "/", "*", "\\", "\n", " ", "{", "}", "[", "]", "<", ">", "-", "#", "$", "@", "(", ")", "a", "B", "9", ".", ":", "=", "|", "&", "${", "/*", "*/", "<#", "#>", '"""', "R\"(", "--", "\t", "é", "FROM ", "#include "];
  let seed = 7;
  const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed; };
  for (let n = 0; n < 500; n++) {
    let s = "";
    for (let i = 0, len = rnd() % 90; i < len; i++) s += alphabet[rnd() % alphabet.length];
    for (const l of langs) assert.strictEqual(md.highlight(l, s).map((x) => x.s).join(""), s, l + " " + JSON.stringify(s));
  }
});

test("a large block of each new language is fast", () => {
  for (const [l, c] of Object.entries(SAMPLES)) {
    const big = (c + "\n").repeat(Math.ceil(39000 / (c.length + 1))).slice(0, 39990);
    const t0 = Date.now();
    md.highlight(l, big);
    assert.ok(Date.now() - t0 < 1500, l + " took " + (Date.now() - t0) + " ms");
  }
  const nasty = "x = /" + "a".repeat(20000);
  const t0 = Date.now(); md.highlight("js", nasty); assert.ok(Date.now() - t0 < 1500, "regex scan");
});

test("a fenced block in a chat message gets the colours (language names with + and #)", () => {
  const spans = (lang, code) => md.highlight(lang, code).filter((x) => x.c).length;
  for (const [lang, code] of [["c++", "int main() { return 0; }"], ["c#", "class A { }"], ["Dockerfile", "FROM x\nRUN y"], ["YAML", "a: 1"], ["PS1", "Get-Item -Path x"]]) assert.ok(spans(lang, code) > 0, lang);
  assert.strictEqual(md.highlight("text", "int main"), null);
});

test("with no language given: #include and FROM are guessed", () => {
  assert.ok(md.highlight("", "#include <stdio.h>\nint x;").some((x) => x.c === "kw" && x.s === "#include"));
  assert.ok(md.highlight("", "FROM alpine:3.19 AS base\nRUN ls").some((x) => x.c === "kw" && x.s === "FROM"));
  assert.ok(md.highlight("", "from os import path").some((x) => x.c === "kw"), "Python still wins for lower-case from");
});

// ---------------------------------------------------------------- planted bugs: a mutated copy of the source must FAIL the checks
function mutated(find, repl) {
  assert.ok(SRC.includes(find), "the text to mutate exists: " + find.slice(0, 40));
  return mk(load(SRC.replace(find, () => repl)));
}
function mustFail(name, find, repl, fn) {
  test("planted bug: " + name, () => {
    fn(mk(md));                                           // the clean source passes
    assert.throws(() => fn(mutated(find, repl)), name);   // the broken source is caught
  });
}
mustFail("SQL comment rule broken (-- no longer a comment)", 're("--[^\\\\n]*")', 're("==[^\\\\n]*")', (t) => t.has("sql", SAMPLES.sql, "com", "-- a comment"));
mustFail("SQL keywords become case-sensitive", "{ ci: true, noCaps: true }", "{ noCaps: true }", (t) => t.has("sql", "SELECT a FROM b", "kw", "SELECT"));
mustFail("C preprocessor accepted in the middle of a line", '(/^[ \\t]*$/.test(lineHead(code, i)) ? "kw" : null) };\n  const includeHdr', '"kw" };\n  const includeHdr', (t) => t.hasNot("c", "int a = 3; #x", "kw", "#x"));
mustFail("YAML: any # becomes a comment", '(i === 0 || " \\t\\n".includes(code[i - 1]) ? "com" : null)', '"com"', (t) => t.hasNot("yaml", SAMPLES.yaml, "com", "#frag"));
mustFail("Kotlin block comments stop being nested", "kotlin: [WS, cLine, nestedBlock,", "kotlin: [WS, cLine, cBlock,", (t) => t.has("kotlin", SAMPLES.kotlin, "com", "/* outer /* nested */ still comment */")) ;
mustFail("Dockerfile: instruction words are keywords anywhere", '(/^[ \\t]*$/.test(head) || /^[ \\t]*onbuild[ \\t]+$/i.test(head))', "true", (t) => t.hasNot("dockerfile", "RUN echo run copy", "kw", "copy"));
mustFail("JS regex literal accepted after an identifier (division)", 'return KW_BEFORE_RE.has(code.slice(a, k + 1)) ? "str" : null;', 'return "str";', (t) => t.hasNot("js", "x = a / b / c;", "str", "/ b /"));
mustFail("template literal expression is no longer lexed", "for (const t of lex(code.slice(j + 2, innerEnd), RULES.js)) toks.push(t);", "toks.push({ c: 'str', s: code.slice(j + 2, innerEnd) });", (t) => t.has("js", "const m = `a ${f(1)} b`;", "fn", "f"));
