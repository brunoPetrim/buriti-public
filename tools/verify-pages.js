#!/usr/bin/env node
// Independent check of the published pages. It does not reuse the generator's code.
//   node tools/verify-pages.js              checks every page, sitemap.xml, robots.txt and CNAME; exit 1 on any problem
//   node tools/verify-pages.js --self-test  plants faults in memory (no file is changed) and requires each to be caught
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const SITE = "https://buriti.ai/";
const LANGS = fs.readdirSync(path.join(ROOT, "i18n"))
  .filter((f) => f.endsWith(".json") && f !== "_source_en.json").map((f) => f.slice(0, -5)).sort();
const SOURCE = JSON.parse(fs.readFileSync(path.join(ROOT, "i18n", "_source_en.json"), "utf8"));
const HTML_LANG = { en: "en", pt: "pt-BR", zh: "zh-Hans" };
const HREFLANG = { fil: "tl" };
const RTL = new Set(["ar", "ur"]);
const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);

const PAGES = [{ path: "" }, { path: "download/" }]; // the front page and the download page (tools/i18n-site.js)
const urlOf = (l, p = "") => (l === "en" ? SITE : SITE + l + "/") + p;
const fileOf = (l, p = "") => (l === "en" ? "" : l + "/") + p + "index.html";
const wantFor = (p) => new Map([["en", SITE + p], ["x-default", SITE + p], ...LANGS.map((l) => [HREFLANG[l] || l, urlOf(l, p)])]);
const norm = (s) => String(s).replace(/\s+/g, " ").trim();
const decode = (s) => s.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

const disk = (rel) => {
  const f = path.join(ROOT, rel);
  return fs.existsSync(f) && fs.statSync(f).isFile() ? fs.readFileSync(f, "utf8").replace(/\r\n/g, "\n") : null;
};

// Elements with their attributes and inner HTML, plus the tag balance errors.
function scan(html) {
  const re = /<!--[\s\S]*?-->|<(\/?)([a-zA-Z][\w:-]*)((?:"[^"]*"|'[^']*'|[^>"'])*?)(\/?)>/g;
  const elements = [], stack = [], errors = [];
  let m;
  while ((m = re.exec(html))) {
    if (m[0].startsWith("<!--")) continue;
    const tag = m[2].toLowerCase();
    if (m[1]) {
      const top = stack.pop();
      if (!top || top.tag !== tag) { errors.push(`unbalanced tags: </${tag}> closes ${top ? "<" + top.tag + ">" : "nothing"}`); break; }
      top.inner = html.slice(top.from, m.index);
      continue;
    }
    const attrs = {};
    for (const a of m[3].matchAll(/([^\s=\/"']+)(?:\s*=\s*"([^"]*)")?/g)) attrs[a[1].toLowerCase()] = a[2] === undefined ? "" : a[2];
    const el = { tag, attrs, from: m.index + m[0].length, inner: "" };
    elements.push(el);
    if (VOID.has(tag) || m[4]) continue;
    if (tag === "script" || tag === "style") {
      const end = html.indexOf("</" + tag, el.from);
      if (end < 0) { errors.push(`unbalanced tags: <${tag}> never closed`); break; }
      el.inner = html.slice(el.from, end);
      re.lastIndex = html.indexOf(">", end) + 1;
      continue;
    }
    stack.push(el);
  }
  if (!errors.length && stack.length) errors.push("unbalanced tags: never closed: " + stack.map((e) => e.tag).join(", "));
  return { elements, errors };
}

function alternatesOf(elements) {
  return elements.filter((e) => e.tag === "link" && e.attrs.rel === "alternate" && "hreflang" in e.attrs)
    .map((e) => [e.attrs.hreflang, e.attrs.href]);
}

function sameAlternates(list, p = "") {
  const WANT = wantFor(p);
  return list.length === WANT.size && new Set(list.map((x) => x[0])).size === WANT.size && list.every(([h, u]) => WANT.get(h) === u);
}

function verify(read) {
  const problems = [];
  const parsed = new Map();
  for (const pg of PAGES) if (read(fileOf("en", pg.path)) === null) return [fileOf("en", pg.path) + " is missing"];
  const marked = (els) => els.filter((e) => "data-i18n" in e.attrs || "data-i18n-a" in e.attrs)
    .map((e) => e.tag + ":" + (e.attrs["data-i18n"] || "") + ":" + (e.attrs["data-i18n-a"] || "")).join(",");
  for (const pg of PAGES) {
  const rootMarks = marked(scan(read(fileOf("en", pg.path))).elements);

  for (const l of ["en", ...LANGS]) {
    const rel = fileOf(l, pg.path), bad = (msg) => problems.push(rel + ": " + msg);
    const html = read(rel);
    if (html === null) { bad("missing"); continue; }
    const { elements, errors } = scan(html);
    errors.forEach(bad);
    parsed.set(urlOf(l, pg.path), elements);

    const top = elements.find((e) => e.tag === "html");
    if (!top || top.attrs.lang !== (HTML_LANG[l] || l)) bad("wrong <html lang>");
    if (!top || (top.attrs.dir || "ltr") !== (RTL.has(l) ? "rtl" : "ltr")) bad("wrong dir");
    const canon = elements.filter((e) => e.tag === "link" && e.attrs.rel === "canonical");
    if (canon.length !== 1 || canon[0].attrs.href !== urlOf(l, pg.path)) bad("wrong canonical");
    if (!sameAlternates(alternatesOf(elements), pg.path)) bad("hreflang set is incomplete or wrong");
    if (elements.some((e) => e.tag === "base")) bad("<base> would break the anchor links");

    if (!top || (top.attrs["data-site-path"] || "") !== pg.path) bad("wrong data-site-path");
    if (l !== "en") {
      if (!top || top.attrs["data-page-lang"] !== l) bad("wrong data-page-lang");
      const tr = JSON.parse(read("i18n/" + l + ".json"));
      if (marked(elements) !== rootMarks) bad("translatable elements differ from the English page");
      let english = 0;
      for (const e of elements) {
        const k = e.attrs["data-i18n"];
        if (k && tr[k]) {
          // title is text, everything else is markup; links were moved one folder up
          const got = norm(e.inner.replace(/(\s(?:href|src)=")\.\.\/(?![#"])/g, "$1"));
          const ok = e.tag === "title" ? decode(got) === decode(norm(tr[k])) : got === norm(tr[k]);
          if (!ok) english++;
        }
        const ka = e.attrs["data-i18n-a"];
        if (ka && tr[ka]) {
          const name = e.tag === "img" ? "alt" : e.tag === "meta" ? "content" : "aria-label";
          if (decode(e.attrs[name] || "") !== decode(String(tr[ka]).trim())) english++;
        }
      }
      if (english) bad(english + " text(s) are not the translation");
      if (!elements.some((e) => e.tag === "title" && "data-i18n" in e.attrs)) bad("no translatable <title>");
      if (!elements.some((e) => e.tag === "meta" && e.attrs.name === "description" && "data-i18n-a" in e.attrs)) bad("no meta description");
      const btn = elements.find((e) => e.attrs.id === "theme-toggle");
      for (const k of ["x_to_light", "x_to_dark", "x_switch_light", "x_switch_dark"]) {
        const name = "data-" + k.slice(2).replace(/_/g, "-");
        if (!btn || decode(btn.attrs[name] || "") !== decode(String(tr[k] || SOURCE[k]).trim())) bad("theme button text " + name);
      }
    }

    // links: relative ones must reach a file, anchors must exist on this same page
    const ids = new Set(elements.map((e) => e.attrs.id).filter(Boolean));
    for (const e of elements) {
      if (!["link", "script", "img", "a", "source"].includes(e.tag)) continue;
      for (const name of ["href", "src"]) {
        const v = e.attrs[name];
        if (v === undefined) continue;
        if (v.startsWith("#")) { if (!ids.has(v.slice(1))) bad("anchor without target: " + v); continue; }
        if (/^[a-z][a-z0-9+.-]*:/i.test(v) && !v.startsWith(SITE)) continue;
        let target = v.startsWith(SITE) ? v.slice(SITE.length)
          : path.posix.normalize(path.posix.join(v.startsWith("/") ? "/" : path.posix.dirname(rel), v)).replace(/^\//, "");
        target = target.split(/[?#]/)[0];
        if (target === "" || target === "." || target.endsWith("/")) target = (target === "." ? "" : target) + "index.html";
        if (target.startsWith("..") || (read(target) === null)) bad("broken link: " + v);
      }
    }
  }
  }

  // reciprocity: every page a page points to must exist and point back
  for (const [url, elements] of parsed)
    for (const [h, other] of alternatesOf(elements)) {
      const back = parsed.get(other);
      if (!back) problems.push(`${url}: hreflang ${h} points to a page that does not exist`);
      else if (!alternatesOf(back).some((p) => p[1] === url)) problems.push(`${url}: ${other} does not link back`);
    }

  const map = read("sitemap.xml") || "";
  const blocks = [...map.matchAll(/<url>([\s\S]*?)<\/url>/g)].map((m) => m[1]);
  const locs = blocks.map((b) => (b.match(/<loc>([^<]*)<\/loc>/) || [])[1]);
  const all = PAGES.flatMap((pg) => ["en", ...LANGS].map((l) => urlOf(l, pg.path)));
  if (locs.length !== all.length || !all.every((u) => locs.includes(u))) problems.push("sitemap.xml: wrong list of pages");
  if (!map.includes('xmlns:xhtml="http://www.w3.org/1999/xhtml"')) problems.push("sitemap.xml: xhtml namespace missing");
  blocks.forEach((b, i) => {
    const list = [...b.matchAll(/<xhtml:link rel="alternate" hreflang="([^"]*)" href="([^"]*)"\/>/g)].map((m) => [m[1], m[2]]);
    const pg = PAGES.find((x) => x.path && String(locs[i]).endsWith("/" + x.path)) || PAGES[0];
    if (!sameAlternates(list, pg.path)) problems.push("sitemap.xml: wrong alternates for " + locs[i]);
  });
  if (!(read("robots.txt") || "").includes("Sitemap: " + SITE + "sitemap.xml")) problems.push("robots.txt: sitemap line missing");
  if (norm(read("CNAME") || "") !== "buriti.ai") problems.push("CNAME changed or missing");
  return problems;
}

// Binary files only need to exist; reading them as text is enough for that.
function selfTest() {
  if (verify(disk).length) { console.log("self-test needs a clean tree first: run without --self-test"); return 1; }
  const l = LANGS.includes("pt") ? "pt" : LANGS[0];
  const page = fileOf(l);
  const faults = [
    ["missing page", page, () => null],
    ["wrong lang", page, (s) => s.replace(/<html lang="[^"]*"/, '<html lang="en"')],
    ["wrong dir", "ar/index.html", (s) => s.replace('dir="rtl"', 'dir="ltr"')],
    ["wrong canonical", page, (s) => s.replace(`rel="canonical" href="${urlOf(l)}"`, `rel="canonical" href="${SITE}"`)],
    ["hreflang entry removed", page, (s) => s.replace(/<link rel="alternate" hreflang="es"[^>]*>\n/, "")],
    ["hreflang removed from root", "index.html", (s) => s.replace(/<link rel="alternate" hreflang="[^"]*"[^>]*>\n/g, "")],
    ["English left in the page", page, (s) => s.replace(/(<h2 data-i18n="6f068341">)[^<]*/, "$1What is Buriti")],
    ["broken asset link", page, (s) => s.replace("../assets/site.css", "assets/site.css")],
    ["unclosed tag", page, (s) => s.replace("</section>", "")],
    ["download page missing", fileOf(l, "download/"), () => null],
    ["download page: wrong canonical", fileOf(l, "download/"), (s) => s.replace(`rel="canonical" href="${urlOf(l, "download/")}"`, `rel="canonical" href="${urlOf(l)}"`)],
    ["download page: language selector would leave the page", fileOf(l, "download/"), (s) => s.replace(/ data-site-path="download\/"/, "")],
    ["sitemap page removed", "sitemap.xml", (s) => s.replace(/  <url>[\s\S]*?<\/url>\n/, "")],
  ];
  let missed = 0;
  for (const [name, rel, change] of faults) {
    const original = disk(rel);
    const changed = original === null ? null : change(original);
    if (changed === original) { console.log("NOT PLANTED  " + name); missed++; continue; }
    const found = verify((r) => (r === rel ? changed : disk(r)));
    console.log((found.length ? "caught       " : "MISSED       ") + name + (found.length ? "  -> " + found[0] : ""));
    if (!found.length) missed++;
  }
  console.log(missed ? `self-test FAILED: ${missed}` : `self-test OK: ${faults.length} planted faults caught`);
  return missed ? 1 : 0;
}

if (process.argv.includes("--self-test")) process.exit(selfTest());
const problems = verify(disk);
problems.forEach((p) => console.log(p));
console.log(problems.length ? `\nFAILED: ${problems.length} problem(s)` : `OK: ${(LANGS.length + 1) * PAGES.length} pages, sitemap.xml, robots.txt and CNAME`);
process.exit(problems.length ? 1 : 0);
