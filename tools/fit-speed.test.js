// Test of web/fit-speed.js (A44): the "Estimate the speed" button under the memory check of an installed model that does not fit.
// A small fake DOM and a fake api(): no browser, no server. The same scenarios run against MUTATED copies of the source (a planted bug each);
// every mutant must make a scenario fail. The texts are the English fallback inside the file (the translations come later), which must also
// be exactly the English of the same keys in the app texts (web/i18n5.js).
// Run: node --test tools/fit-speed.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(ROOT, "web", "fit-speed.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 6) { for (let i = 0; i < n; i++) await tick(); }

class Text { constructor(s) { this.nodeType = 3; this.data = String(s); } get textContent() { return this.data; } }
class El {
  constructor(tag) { this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.className = ""; this.onclick = null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  append(...ns) { for (const n of ns) this.children.push(n); }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { this.children = []; if (s !== "") this.append(new Text(s)); }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in fit-speed.js"); }
  click() { return this.onclick ? this.onclick({ preventDefault() {} }) : undefined; }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  all(pred) { const r = []; this.walk((n) => { if (pred(n)) r.push(n); }); return r; }
}
const doc = { createElement: (t) => new El(t), createTextNode: (s) => new Text(s) };

// the page's own h(): taken from web/index.html so that the test uses the real one
const H = /^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m.exec(INDEX);
assert.ok(H, "h() is missing from web/index.html");

function boot(src, server) {
  const calls = [], announced = [];
  const S = Object.assign({ status: 200, body: { tps_upper: 0.31, disk_mb_s: 152.4, maybe_cached: false, basis: "dense" }, hold: null }, server || {});
  const ctx = {
    document: doc, console, encodeURIComponent, Math, String, Number, Error, JSON, RegExp,
    t: (k) => k, // no translation yet: the file falls back to its own English
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) { /* plain */ } return String(m); },
    announce: (m) => announced.push(m),
    api: async (p) => {
      calls.push(p);
      if (S.hold) await S.hold;
      if (S.status >= 400) throw new Error(typeof S.body === "string" ? S.body : JSON.stringify(S.body));
      return { json: async () => S.body };
    },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(H[0] + "\nthis.h = h;", ctx);
  vm.runInContext(src, ctx);
  return { ctx, calls, announced, S, make: (m) => ctx.window.fitSpeedButton(m) };
}
const NOFIT = { name: "big-model-Q4_K_M.gguf", size: 20e9, fit: { verdict: "no_fit", reason: "{}" } };
const btnOf = (el) => el.all((n) => n.tag === "button")[0];
const outOf = (el) => el.all((n) => /fit-speed-out/.test(n.className))[0];

const SCEN = {
  async onlyForNoFitGguf(src) {
    const p = boot(src);
    assert.ok(p.make(NOFIT), "a model that does not fit gets the button");
    assert.equal(p.make({ name: "a.gguf", fit: { verdict: "fits" } }), null, "fits: none");
    assert.equal(p.make({ name: "a.gguf", fit: { verdict: "tight" } }), null, "tight: none");
    assert.equal(p.make({ name: "a.gguf", fit: { verdict: "unknown" } }), null, "unknown: none");
    assert.equal(p.make({ name: "a.gguf" }), null, "no verdict: none");
    assert.equal(p.make({ name: "mlx/some-model", fit: { verdict: "no_fit" } }), null, "an MLX folder is not a file to read");
    assert.ok(p.make({ name: "x.GGUF", fit: { verdict: "no_fit" } }), "the extension is not case sensitive");
    assert.ok(p.make({ name: "x", path: "C:\\models\\y.gguf", fit: { verdict: "no_fit" } }), "a model chosen by path");
  },
  async realButton(src) {
    const el = boot(src).make(NOFIT);
    const b = btnOf(el);
    assert.ok(b, "a real <button>");
    assert.equal(b.getAttribute("type"), "button");
    assert.equal(b.textContent, "Estimate the speed");
    assert.match(b.getAttribute("aria-label"), /big-model-Q4_K_M\.gguf/);
    assert.equal(el.all((n) => n.tag === "div" && n.onclick).length, 0, "no div with a click handler");
  },
  async clickShowsOneLineAndAnnounces(src) {
    const p = boot(src);
    const el = p.make(NOFIT);
    assert.equal(p.calls.length, 0, "nothing is measured before the click");
    await btnOf(el).click(); await settle();
    assert.deepEqual(p.calls, ["/fit/speed?path=big-model-Q4_K_M.gguf"]);
    const line = outOf(el).textContent;
    assert.match(line, /^At most about 0\.3 tokens per second \(the disk reads 152 MB per second\)\./);
    assert.match(line, /upper bound set by the disk, not a measurement of the model/);
    assert.match(line, /prompt is slower/);
    assert.ok(!/memory because the file was read recently/.test(line), "no cached warning when the disk was not cached");
    assert.deepEqual(p.announced, [line], "the same line is announced once");
  },
  async pathIsEncoded(src) {
    const p = boot(src);
    const el = p.make({ name: "a b.gguf", path: "C:\\m odels\\a&b.gguf", fit: { verdict: "no_fit" } });
    await btnOf(el).click(); await settle();
    assert.equal(p.calls[0], "/fit/speed?path=" + encodeURIComponent("C:\\m odels\\a&b.gguf"));
  },
  async cachedAndAssumedWarnings(src) {
    const p = boot(src, { body: { tps_upper: 2.5, disk_mb_s: 3500, maybe_cached: true, basis: "dense_assumed" } });
    const el = p.make(NOFIT);
    await btnOf(el).click(); await settle();
    const line = outOf(el).textContent;
    assert.match(line, /^At most about 2\.5 tokens per second/);
    assert.match(line, /answered from memory because the file was read recently/);
    assert.match(line, /counted as a dense model/);
  },
  async numbers(src) {
    for (const [tps, want] of [[0.04, "less than 0.1"], [0.1, "0.1"], [9.96, "10.0"], [12.6, "13"], [250.4, "250"]]) {
      const p = boot(src, { body: { tps_upper: tps, disk_mb_s: 100.2, maybe_cached: false, basis: "moe" } });
      const el = p.make(NOFIT);
      await btnOf(el).click(); await settle();
      assert.ok(outOf(el).textContent.startsWith("At most about " + want + " tokens per second (the disk reads 100 MB"), tps + " -> " + outOf(el).textContent);
    }
  },
  async errorShowsTheEnglishAndAnnounces(src) {
    const body = JSON.stringify({ code: "err_fit_speed_bad_path", args: [], en: "That is not a model file (.gguf) that exists on this computer." });
    const p = boot(src, { status: 404, body });
    const el = p.make(NOFIT);
    await btnOf(el).click(); await settle();
    assert.equal(outOf(el).textContent, "That is not a model file (.gguf) that exists on this computer.");
    assert.deepEqual(p.announced, [outOf(el).textContent]);
    assert.equal(btnOf(el).getAttribute("aria-disabled"), null, "the button works again");
  },
  async oneMeasurementAtATime(src) {
    let release; const hold = new Promise((r) => { release = r; });
    const p = boot(src, { hold });
    const el = p.make(NOFIT);
    btnOf(el).click(); await settle();
    assert.equal(outOf(el).textContent, "Measuring the disk…");
    assert.equal(btnOf(el).getAttribute("aria-disabled"), "true");
    btnOf(el).click(); btnOf(el).click(); await settle();
    assert.equal(p.calls.length, 1, "a click while measuring does not start another read");
    release(); await settle();
    assert.equal(btnOf(el).getAttribute("aria-disabled"), null);
  },
};

// planted bugs: each must make at least one scenario fail
const MUTANTS = [
  ['m.fit.verdict !== "no_fit"', 'm.fit.verdict === "no_fit"'],
  ["/\\.gguf$/i.test(k)", "true"],
  ["announce(line);", ""],
  ["if (busy) return;", ""],
  ["if (r.maybe_cached) parts.push", "if (true) parts.push"],
  ["if (r.maybe_cached) parts.push", "if (false) parts.push"],
  ["v < 10 ? v.toFixed(1)", "v < 10 ? v.toFixed(3)"],
  ["if (!(v >= 0.1)) return tx(\"fit_speed_tiny\");", ""],
  ["encodeURIComponent(m.path || m.name)", "(m.path || m.name)"],
  ["tm(e && e.message ? e.message : String(e))", "String(e && e.message)"],
  ["tx(\"fit_speed_bound\")];", "\"\"];"],
  ["busy = false; btn.removeAttribute(\"aria-disabled\");", "busy = false;"],
  ["if (r.basis === \"dense_assumed\") parts.push(tx(\"fit_speed_assumed\"));", ""],
  ["type: \"button\", class: \"btn sec sm\"", "class: \"btn sec sm\""],
];

for (const [name, fn] of Object.entries(SCEN)) test("fit-speed scenario: " + name, () => fn(SRC));

test("fit-speed: every planted bug is caught", async () => {
  for (const [from, to] of MUTANTS) {
    assert.ok(SRC.includes(from), "the plant target moved in web/fit-speed.js: " + from);
    const mutated = SRC.split(from).join(to);
    let caught = false;
    for (const fn of Object.values(SCEN)) { try { await fn(mutated); } catch (e) { caught = true; break; } }
    assert.ok(caught, "no scenario fails for the planted bug: " + from);
  }
});

test("fit-speed: wiring in the page, the server, the dev list and the route class", () => {
  assert.ok(INDEX.includes('<script src="/fit-speed.js"></script>'));
  assert.ok(INDEX.includes('window.fitSpeedButton ? window.fitSpeedButton(m) : null'), "the installed model card calls it");
  const srv = LF(fs.readFileSync(path.join(ROOT, "src", "server.rs"), "utf8"));
  assert.ok(srv.includes('.route("/fit-speed.js", get(|| async { js(web!("fit-speed.js")) }))'));
  assert.ok(srv.includes('.route("/fit/speed", get(crate::fit_speed::handler))'));
  assert.ok(fs.readFileSync(path.join(ROOT, "src", "webdev.rs"), "utf8").includes('"fit-speed.js"'));
  assert.match(fs.readFileSync(path.join(ROOT, "src", "lan.rs"), "utf8"), /\("\/api\/fit\/speed", OWNER\)/);
  assert.ok(!/innerHTML/.test(SRC), "no innerHTML");
});

test("fit-speed: the English fallback equals the app texts of the same keys", () => {
  const en = require("./lib-i18n-en.js").english();
  const ctx = { window: {}, t: (k) => k }; vm.createContext(ctx);
  vm.runInContext(SRC + "\n", Object.assign(ctx, { h() {}, api() {}, tm() {}, announce() {} }));
  const EN = ctx.window.fitSpeedPure.EN;
  assert.ok(Object.keys(EN).length >= 8, "the fallback holds the texts");
  for (const [k, v] of Object.entries(EN)) assert.equal(en[k], v, "app text of " + k);
});
