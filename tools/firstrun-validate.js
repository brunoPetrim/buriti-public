// First run, profile and soak checks of the release program (D162, manual workflow validate-firstrun.yml; also runnable locally).
// Own program only, on 127.0.0.1, with temporary folders; the only network use is the program's own download of tiny catalog models
// (SHA-256 checked by the program). Nothing third-party is started.
//
//   node tools/firstrun-validate.js --bin target/release/buriti [--out ci-out] [--only profile,port,soak] [--requests 300] [--sample-every 50]
//
// Sections:
//   profile  where the history key and the API key are created on this OS (read from src/config.rs: Linux $XDG_CONFIG_HOME or
//            ~/.config, macOS ~/Library/Application Support, Windows %APPDATA%, always in a folder `Buriti`), their modes (0600 on Unix),
//            the mode of the folder, BURITI_KEY_FILE, BURITI_HOME (also with spaces and non-ASCII), the default data folder next to the
//            executable, a history file that survives a kill -9 and cannot be read with another key, an unwritable profile folder
//   port     8421 busy -> next free port, port.txt, the saved port is kept, a second instance on the same data folder, BURITI_PORT
//            busy or invalid, a damaged port.txt, loopback only
//   soak     the smallest non-thinking native catalog model downloaded by the program, N chat requests (2 at a time, half through
//            /api/chat and half through /v1), RSS at the start, every K requests and at the end (numbers and slope; NOISE is
//            labelled), model swaps BY NAME through /v1 between 3 tiny catalog models (D146), and the idle unload (D85)
// Output: <out>/firstrun.json, read by tools/ci-firstrun.js (section `firstrun` of the CI report). Exit 0 when no step failed.
"use strict";
const fs = require("fs");
const os = require("os");
const net = require("net");
const path = require("path");
const { execFileSync } = require("child_process");
const L = require("./netlab.js");

const SCHEMA = "buriti-firstrun/1";

// Unix modes that must be private (ROADMAP item 145 a, D466): the history folder and the profile folder 0700, a saved chat file 0600.
// Only the keys given are judged; returns the list of problems (empty = fine).
function judgePrivateModes(f) {
  const want = { history_folder: "700", profile_folder: "700", chat_file: "600" };
  const bad = [];
  for (const k of Object.keys(want)) if (f && f[k] !== undefined && f[k] !== want[k]) bad.push(`${k} is ${f[k]}, expected ${want[k]}`);
  return bad;
}
const { sleep, need } = L;
const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };

// resident memory of a process in bytes (null when it cannot be read)
function rssBytes(pid) {
  try {
    if (process.platform === "linux") {
      const m = /VmRSS:\s+(\d+) kB/.exec(fs.readFileSync(`/proc/${pid}/status`, "utf8"));
      return m ? +m[1] * 1024 : null;
    }
    if (process.platform === "win32") {
      const t = String(execFileSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", `(Get-Process -Id ${pid}).WorkingSet64`], { encoding: "utf8", timeout: 20000 })).trim();
      return /^\d+$/.test(t) ? +t : null;
    }
    const t = String(execFileSync("ps", ["-o", "rss=", "-p", String(pid)], { encoding: "utf8", timeout: 10000 })).trim();
    return /^\d+$/.test(t) ? +t * 1024 : null;
  } catch (_) { return null; }
}

// `Key:   123 kB` of /proc text -> MiB with one decimal, null when the line is missing or has no kB unit.
// (The old regex was a plain string, where backslash-s and backslash-d lose their backslash: nothing matched, which is why the
// anon/file columns of the soak were empty in the CI report of 2026-12-07. String.raw keeps them.)
function kbLine(text, key) {
  const m = new RegExp(String.raw`^${key}:\s+(\d+) kB\s*$`, "m").exec(text);
  return m ? Math.round(+m[1] / 102.4) / 10 : null;
}
// /proc/<pid>/status -> { anon_mib: RssAnon, file_mib: RssFile }
function parseStatusSplit(text) { return { anon_mib: kbLine(text, "RssAnon"), file_mib: kbLine(text, "RssFile") }; }
// /proc/<pid>/smaps_rollup (Linux 4.14+) -> proportional sizes: Rss, anonymous (Pss_Anon, else Anonymous) and file-backed (Pss_File). A missing
// field is null, never a guess: no subtraction, because Shmem and the kernel's own rounding make that a different number.
function parseSmapsRollup(text) {
  const anon = kbLine(text, "Pss_Anon");
  return { smaps_rss_mib: kbLine(text, "Rss"), smaps_anon_mib: anon !== null ? anon : kbLine(text, "Anonymous"), smaps_file_mib: kbLine(text, "Pss_File") };
}
const NO_SMAPS = { smaps_rss_mib: null, smaps_anon_mib: null, smaps_file_mib: null };

// D185: where the resident memory is. Linux: RssAnon (heap, repacked weights, buffers) against RssFile (pages of the mapped model file), plus
// the smaps_rollup split of the same moment (Pss: shared pages counted proportionally); macOS: no equivalent without privileges, recorded as null;
// Windows: private bytes (the heap) next to the working set. A model that is dropped but whose memory stays shows up as ANON that does not fall.
function memSplit(pid) {
  const mib = (b) => Math.round(b / 104857.6) / 10;
  try {
    if (process.platform === "linux") {
      let smaps = NO_SMAPS;
      try { smaps = parseSmapsRollup(fs.readFileSync(`/proc/${pid}/smaps_rollup`, "utf8")); } catch (_) { /* old kernel or no permission: null */ }
      return { ...parseStatusSplit(fs.readFileSync(`/proc/${pid}/status`, "utf8")), ...smaps };
    }
    if (process.platform === "win32") {
      const t = String(execFileSync("powershell", ["-NoProfile", "-NonInteractive", "-Command", `(Get-Process -Id ${pid}).PrivateMemorySize64`], { encoding: "utf8", timeout: 20000 })).trim();
      return /^\d+$/.test(t) ? { private_mib: mib(+t) } : {};
    }
    if (process.platform === "darwin") return { anon_mib: null, file_mib: null, ...NO_SMAPS };
  } catch (_) { /* unreadable: no split */ }
  return {};
}

// least squares slope of y over x; null with fewer than 3 points
function slope(xs, ys) {
  const n = xs.length;
  if (n < 3) return null;
  const mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
  return den ? num / den : null;
}

// What the numbers can say. NOT a verdict: RSS of a process that maps a model file moves with the page cache, the allocator and the
// other work on the machine. "steady growth" needs growth at every one of the last samples AND at least 5% over them.
function judgeRss(samples) {
  const pts = samples.filter((s) => typeof s.rss_mib === "number");
  if (pts.length < 4) return { verdict: "not enough samples", slope_mib_per_100_requests: null, slope_after_warmup_mib_per_100_requests: null };
  const sl = slope(pts.map((p) => p.requests), pts.map((p) => p.rss_mib));
  const warm = pts.filter((p) => p.requests >= 100);
  const sw = slope(warm.map((p) => p.requests), warm.map((p) => p.rss_mib));
  const tail = pts.slice(-4);
  const growing = tail.every((p, i) => i === 0 || p.rss_mib > tail[i - 1].rss_mib);
  const pct = tail[0].rss_mib ? (tail[3].rss_mib - tail[0].rss_mib) / tail[0].rss_mib : 0;
  const r1 = (v) => (v === null ? null : Math.round(v * 100) / 100);
  return {
    slope_mib_per_100_requests: r1(sl * 100),
    slope_after_warmup_mib_per_100_requests: r1(sw === null ? null : sw * 100),
    growth_every_one_of_the_last_4_samples: growing,
    growth_over_the_last_4_samples_percent: Math.round(pct * 1000) / 10,
    verdict: growing && pct >= 0.05 ? "STEADY GROWTH in the last samples (possible leak: look at the numbers)" : "no steady growth seen",
    label: "noise: one run on a shared runner, RSS includes the mapped model and the page cache; a verdict of 'no steady growth' is not proof of no leak, and a growth is a reason to look, not a proof",
  };
}

async function run(opts) {
  const exe = opts.exe;
  const out = opts.out || "ci-out";
  fs.mkdirSync(out, { recursive: true });
  const only = opts.only ? new Set(opts.only.split(",")) : null;
  const want = (s) => !only || only.has(s);
  const secrets = [];
  const temps = [];
  const redact = L.makeRedactor(secrets);
  const R = { schema: SCHEMA, platform: process.platform, arch: process.arch, node: process.version, binary: null, sections: {}, facts: {}, notes: [] };
  const sec = (name, what) => { const r = L.recorder(redact); R.sections[name] = { what, steps: r.steps, facts: {} }; return r; };
  const mk = (tag) => { const d = L.mkTemp(tag); temps.push(d); secrets.push(d); return d; };
  const apps = [];
  const start = async (o) => {
    const a = await L.launchApp(o);
    if (a.token) secrets.push(a.token);
    apps.push(a);
    return a;
  };
  const startOk = async (o) => { const a = await start(o); need(a.ok, "the program did not start: " + redact(a.log().slice(0, 300)).replace(/\s+/g, " ") + (a.exited() ? " (exited " + JSON.stringify(a.exited()) + ")" : "")); return a; };
  const servers = [];
  const isUnix = process.platform !== "win32";
  // the folder the program is expected to use for the profile, from src/config.rs (key_file)
  const expectedProfileDir = (env) => {
    if (process.platform === "win32") return path.join(env.APPDATA, "Buriti");
    if (process.platform === "darwin") return path.join(env.HOME, "Library", "Application Support", "Buriti");
    return path.join(env.XDG_CONFIG_HOME || path.join(env.HOME, ".config"), "Buriti");
  };

  try {
    if (!fs.existsSync(exe)) { R.notes.push("the executable was not found: " + path.basename(exe)); return finish(R, out, temps, servers, apps, redact); }
    R.binary = { file: path.basename(exe), bytes: fs.statSync(exe).size };

    // ------------------------------------------------------------------------------------------------ profile
    if (want("profile")) {
      const rec = sec("profile", "where the history key and the API key are created, their modes, BURITI_HOME and BURITI_KEY_FILE, the default data folder");
      // a throw-away "user home": HOME, APPDATA and USERPROFILE point at it; XDG_CONFIG_HOME is removed unless given (null = removed)
      const prof = (extra) => { const h = mk("fr-userhome"); return { HOME: h, APPDATA: path.join(h, "AppData"), USERPROFILE: h, XDG_CONFIG_HOME: (extra && extra.XDG_CONFIG_HOME) || null }; };
      const withProfile = async (extra, o = {}) => {
        const env = prof(extra);
        const home = o.home || mk("fr-home");
        const a = await startOk({ exe, home, profile: false, env: { ...env, ...(o.env || {}) } });
        a.home = home; a.userEnv = env; a.dir = expectedProfileDir(env);
        return a;
      };
      let a = null;
      try {
        a = await withProfile({});
        const dir = a.dir;
        await rec.step(`the history key (key.bin) and the API key (api-key.txt) are created in the user profile (${process.platform === "win32" ? "%APPDATA%\\Buriti" : process.platform === "darwin" ? "~/Library/Application Support/Buriti" : "$XDG_CONFIG_HOME or ~/.config, then Buriti"}), not in the data folder`, async () => {
          need(fs.existsSync(path.join(dir, "key.bin")), "key.bin is not in " + dir.replace(a.userEnv.HOME, "~"));
          need(fs.existsSync(path.join(dir, "api-key.txt")), "api-key.txt is not there");
          need(fs.statSync(path.join(dir, "key.bin")).size === 32, "key.bin is not 32 bytes");
          need(!fs.existsSync(path.join(a.home, "key.bin")) && !fs.existsSync(path.join(a.home, "api-key.txt")), "a key file is next to the data");
          const key = fs.readFileSync(path.join(dir, "api-key.txt"), "utf8").trim();
          secrets.push(key);
          need(/^buriti-[0-9a-f]{64}$/.test(key), "the API key has an unexpected shape");
          R.sections.profile.facts.profile_folder = dir.replace(a.userEnv.HOME, "<user home>").replace(a.userEnv.APPDATA || "\u0000", "<APPDATA>");
          return "found in " + R.sections.profile.facts.profile_folder;
        });
        if (isUnix) {
          await rec.step("key.bin and api-key.txt have mode 0600 (the code sets it)", async () => {
            const m = ["key.bin", "api-key.txt"].map((f) => L.modeOf(path.join(dir, f)));
            R.sections.profile.facts.key_file_modes = m;
            need(m.every((x) => x === "600"), "modes " + m.join(","));
            return m.join(",");
          });
          await rec.step("the profile folder the program created is 0700 (write_private sets it on a folder it creates)", async () => {
            const m = L.modeOf(dir);
            R.sections.profile.facts.profile_folder_mode = m;
            const bad = judgePrivateModes({ profile_folder: m });
            R.sections.profile.facts.profile_folder_mode_note = bad.length ? "NOT private: " + bad.join("; ") : "private";
            need(!bad.length, bad.join("; "));
            return `mode ${m}; private`;
          });
          await rec.step("the history folder is 0700 and a saved chat file 0600; the other modes are recorded (ROADMAP item 145 a)", async () => {
            const c = await a.json("POST", "/api/chats");
            need(c.status === 200 && c.j.id, "create chat status " + c.status);
            const p = await a.json("PUT", "/api/chats/" + c.j.id, { title: "t", messages: [{ role: "user", content: "hello" }], model: "" });
            need(p.status === 200, "save status " + p.status);
            const f = {
              data_folder: L.modeOf(a.home), models_folder: L.modeOf(path.join(a.home, "models")), history_folder: L.modeOf(path.join(a.home, "history")),
              chat_file: L.modeOf(path.join(a.home, "history", c.j.id + ".chat")), settings_json: L.modeOf(path.join(a.home, "settings.json")),
              port_txt: L.modeOf(path.join(a.home, "port.txt")),
            };
            R.sections.profile.facts.other_modes = f;
            const bad = judgePrivateModes(f);
            need(!bad.length, bad.join("; ") + " (modes " + JSON.stringify(f) + ")");
            return JSON.stringify(f);
          });
        } else rec.skip("file modes 0600", "Windows has no Unix modes (NTFS ACLs of the profile were not inspected)");
        await rec.step("the API key is the same after a restart and the saved chat reads back after kill -9 (the history key persists)", async () => {
          const key = fs.readFileSync(path.join(a.dir, "api-key.txt"), "utf8").trim();
          const keyBin = fs.readFileSync(path.join(a.dir, "key.bin"));
          const c = await a.json("POST", "/api/chats");
          const marker = "marker-" + Math.random().toString(16).slice(2);
          await a.json("PUT", "/api/chats/" + c.j.id, { title: "t " + marker, messages: [{ role: "user", content: "hello " + marker }], model: "" });
          const ex = await a.kill9();
          need(ex && ex.signal !== undefined, "kill failed");
          const b = await startOk({ exe, home: a.home, profile: false, env: a.userEnv });
          const g = await b.json("GET", "/api/chats/" + c.j.id);
          need(g.status === 200 && JSON.stringify(g.j).includes(marker), "the chat did not read back after the kill: status " + g.status);
          need(fs.readFileSync(path.join(a.dir, "api-key.txt"), "utf8").trim() === key, "the API key changed");
          need(Buffer.compare(fs.readFileSync(path.join(a.dir, "key.bin")), keyBin) === 0, "key.bin changed");
          // another history key cannot read it
          const prof2 = mk("fr-other-profile");
          const c2 = await startOk({ exe, home: a.home, keyFile: path.join(prof2, "Buriti", "key.bin"), env: { BURITI_ALLOW_MULTI: "1" } }); // b still runs on this home: skip the single-instance lock (src/instance.rs)
          const g2 = await c2.json("GET", "/api/chats/" + c.j.id);
          need(g2.status !== 200 && !JSON.stringify(g2.text).includes(marker), "a chat was readable with another key: status " + g2.status);
          const code = L.codeOf(g2.text);
          await c2.stop(); await b.stop();
          return `read back after kill -9; another key gives status ${g2.status}${code ? " " + code : ""}`;
        });
      } catch (e) { rec.steps.push({ name: "profile setup", ok: false, detail: redact(e.message).slice(0, 300) }); } finally { if (a) await a.stop(); }

      // XDG_CONFIG_HOME (Linux only; macOS and Windows do not read it)
      if (process.platform === "linux" || process.platform === "darwin") {
        await rec.step(process.platform === "linux" ? "Linux: XDG_CONFIG_HOME is honoured for the profile folder" : "macOS: XDG_CONFIG_HOME is ignored; the profile stays in ~/Library/Application Support", async () => {
          const xdg = mk("fr-xdg");
          const a2 = await withProfile({ XDG_CONFIG_HOME: xdg });
          try {
            if (process.platform === "linux") { need(fs.existsSync(path.join(xdg, "Buriti", "key.bin")), "no key.bin under XDG_CONFIG_HOME"); return "key.bin under XDG_CONFIG_HOME/Buriti"; }
            need(!fs.existsSync(path.join(xdg, "Buriti")) && fs.existsSync(path.join(a2.dir, "key.bin")), "XDG_CONFIG_HOME was used or the Library folder is empty");
            return "XDG_CONFIG_HOME not used";
          } finally { await a2.stop(); }
        });
      }
      await rec.step("BURITI_KEY_FILE puts the history key where it says and the API key beside it", async () => {
        const kd = mk("fr-keyfile");
        const a2 = await startOk({ exe, home: mk("fr-home"), keyFile: path.join(kd, "sub", "mykey.bin"), env: {} });
        try { need(fs.existsSync(path.join(kd, "sub", "mykey.bin")) && fs.existsSync(path.join(kd, "sub", "api-key.txt")), "files: " + L.listDir(path.join(kd, "sub")).join(",")); } finally { await a2.stop(); }
      });
      await rec.step("BURITI_HOME with spaces and non-ASCII characters works (folders created, a chat saved)", async () => {
        const base = mk("fr-uni");
        const home = path.join(base, "meus dados éção");
        const a2 = await startOk({ exe, home, keyFile: path.join(mk("fr-p"), "Buriti", "key.bin"), env: {} });
        try {
          need(["models", "history", "engine"].every((d) => fs.existsSync(path.join(home, d))), "folders: " + L.listDir(home).join(","));
          const c = await a2.json("POST", "/api/chats");
          const p = await a2.json("PUT", "/api/chats/" + c.j.id, { title: "x", messages: [{ role: "user", content: "oi" }], model: "" });
          need(p.status === 200 && fs.existsSync(path.join(home, "history", c.j.id + ".chat")), "chat not saved: " + p.status);
        } finally { await a2.stop(); }
      });
      await rec.step("without BURITI_HOME the data folder is `buriti-data` next to the executable (a copy of the program in its own folder)", async () => {
        const bin = mk("fr-bin");
        const copy = path.join(bin, path.basename(exe));
        fs.copyFileSync(exe, copy);
        try { fs.chmodSync(copy, 0o755); } catch (_) {}
        const env = prof({});
        const a2 = await startOk({ exe: copy, cwd: mk("fr-cwd"), profile: false, env, port: null });
        try {
          const d = path.join(bin, "buriti-data");
          need(fs.existsSync(path.join(d, "models")) && fs.existsSync(path.join(d, "history")), "no buriti-data next to the executable: " + L.listDir(bin).join(","));
          need(fs.existsSync(path.join(d, "port.txt")), "no port.txt in the data folder");
          const g = await a2.json("GET", "/api/status").catch(() => ({ status: 0 }));
          void g;
          return "data in <exe folder>/buriti-data, port.txt present";
        } finally { await a2.stop(); }
      });
      if (isUnix && typeof process.getuid === "function" && process.getuid() !== 0) {
        await rec.step("an unwritable profile folder: the program stops with a message, no panic", async () => {
          const ro = mk("fr-ro");
          fs.mkdirSync(path.join(ro, "x"));
          fs.chmodSync(path.join(ro, "x"), 0o500);
          try {
            const a2 = await start({ exe, home: mk("fr-home"), keyFile: path.join(ro, "x", "Buriti", "key.bin"), env: {}, timeoutMs: 15000 });
            const ex = a2.exited();
            const log = a2.log();
            await a2.stop();
            need(!/panicked/i.test(log), "a panic: " + redact(log.slice(0, 200)));
            need(!a2.ok && ex && ex.code !== 0 && ex.code !== null, "the program kept running or exited with code " + JSON.stringify(ex));
            return "exit " + ex.code + ": " + redact(log.trim().split(/\r?\n/).pop() || "").slice(0, 140);
          } finally { fs.chmodSync(path.join(ro, "x"), 0o700); }
        });
      } else rec.skip("an unwritable profile folder", isUnix ? "running as root: a 0500 folder is still writable" : "no Unix modes on Windows");
    }

    // ------------------------------------------------------------------------------------------------ port
    if (want("port")) {
      const rec = sec("port", "port fallback when 8421 is busy, port.txt, a second instance, BURITI_PORT");
      const portStart = (home, kd, env) => startOk({ exe, home, keyFile: path.join(kd, "Buriti", "key.bin"), env: env || {}, port: null });
      const occupy = (port) => new Promise((res) => { const s = net.createServer(); s.once("error", (e) => res({ ok: false, err: e.code })); s.listen(port, "127.0.0.1", () => res({ ok: true, close: () => new Promise((r) => s.close(r)) })); });
      const kd = mk("fr-pk");
      const home = mk("fr-ph");
      const busy = await occupy(8421);
      const warnLine = (a) => portBusyWarning(a.log(), 8421);
      let first = null;
      // when something else already holds 8421 (a developer machine with other copies running) that is a real busy port too: the steps run,
      // only the ones that need 8421 to be free again are skipped
      const foreign = !busy.ok;
      if (foreign) R.sections.port.facts.port_8421_was_already_in_use_before_the_test = busy.err;
      {
        try {
          await rec.step("8421 busy: the program takes another free port, tells it in its start-up output and saves it in port.txt", async () => {
            first = await portStart(home, kd);
            need(first.port !== 8421 && first.port >= 1024, "port " + first.port);
            need(warnLine(first), "no warning about 8421 in the start-up output");
            need(fs.readFileSync(path.join(home, "port.txt"), "utf8").trim() === String(first.port), "port.txt says " + fs.readFileSync(path.join(home, "port.txt"), "utf8").trim());
            R.sections.port.facts.fallback_port = first.port;
            return `8421 busy -> ${first.port}; port.txt = ${first.port}; warning printed`;
          });
          if (first && first.ok) {
            await rec.step("a SECOND instance on the same data folder runs on yet another port (both answer; the first token is refused by the second)", async () => {
              const second = await portStart(home, kd, { BURITI_ALLOW_MULTI: "1" }); // two servers on one home on purpose (src/instance.rs)
              try {
                need(second.port !== first.port && second.port !== 8421, "ports " + first.port + " and " + second.port);
                const r1 = await first.json("GET", "/api/settings");
                const r2 = await second.json("GET", "/api/settings");
                need(r1.status === 200 && r2.status === 200, "statuses " + r1.status + " " + r2.status);
                const cross = await fetch(`http://127.0.0.1:${second.port}/api/settings`, { headers: { "X-Buriti-Token": first.token }, signal: AbortSignal.timeout(15000) });
                need(cross.status === 401, "the first instance's token worked on the second: " + cross.status);
                const saved = fs.readFileSync(path.join(home, "port.txt"), "utf8").trim();
                R.sections.port.facts.second_instance = { first: first.port, second: second.port, port_txt_after: saved, note: "port.txt now holds the port of the LAST instance that started; since 0.5.0 the history, settings and index writes take a file lock and are atomic (D186), but this step starts no concurrent writers: the lock is covered only by unit tests with threads" };
                return `ports ${first.port} and ${second.port}; port.txt = ${saved} (the last one started); tokens are per instance`;
              } finally { await second.stop(); }
            });
            await first.stop();
            await rec.step("restart while 8421 is still busy: the saved port is used again, without a warning", async () => {
              const again = await portStart(home, kd);
              try { const saved = Number(fs.readFileSync(path.join(home, "port.txt"), "utf8").trim()); R.sections.port.facts.saved_port_before_restart = saved; need(again.port === saved, "port " + again.port + " instead of the saved " + saved); need(!warnLine(again), "a warning was printed"); } finally { await again.stop(); }
            });
          }
        } finally { if (first) await first.stop(); if (!foreign) await busy.close(); }
        if (foreign) rec.skip("8421 free again: the saved port is kept", "8421 is held by another program on this machine and cannot be released");
        else await rec.step("8421 free again: the program keeps the SAVED port (editors keep their API URL)", async () => {
          const again = await portStart(home, kd);
          try { need(again.port === R.sections.port.facts.saved_port_before_restart, "port " + again.port + " instead of the saved " + R.sections.port.facts.saved_port_before_restart); R.sections.port.facts.keeps_saved_port_after_8421_is_free = true; } finally { await again.stop(); }
        });
      }
      await rec.step("a damaged port.txt is ignored (the default port or the next free one is used)", async () => {
        const h = mk("fr-ph2");
        fs.writeFileSync(path.join(h, "port.txt"), "not-a-port\n");
        const a = await portStart(h, mk("fr-pk2"));
        try { need(a.port >= 1024, "port " + a.port); need(fs.readFileSync(path.join(h, "port.txt"), "utf8").trim() === String(a.port), "port.txt was not rewritten"); return "port " + a.port; } finally { await a.stop(); }
      });
      await rec.step("BURITI_PORT on a busy port: the program stops with a message (no silent fallback)", async () => {
        const b2 = await occupy(0).catch(() => null);
        void b2;
        const srv = net.createServer();
        await new Promise((r) => srv.listen(0, "127.0.0.1", r));
        const p = srv.address().port;
        try {
          const a = await start({ exe, home: mk("fr-h3"), keyFile: path.join(mk("fr-k3"), "Buriti", "key.bin"), env: {}, port: p, timeoutMs: 15000 });
          const ex = a.exited(), log = a.log();
          await a.stop();
          need(!a.ok && ex && ex.code !== 0, "the program started anyway or exit " + JSON.stringify(ex));
          need(/BURITI_PORT/.test(log) && !/panicked/i.test(log), "message: " + redact(log).slice(0, 160));
          return "exit " + ex.code + ": " + redact(log.trim().split(/\r?\n/).pop() || "").slice(0, 140);
        } finally { srv.close(); }
      });
      await rec.step("BURITI_PORT that is not a number: the program stops with a message", async () => {
        const a = await start({ exe, home: mk("fr-h4"), keyFile: path.join(mk("fr-k4"), "Buriti", "key.bin"), env: { BURITI_PORT: "abc" }, port: null, timeoutMs: 15000 }).catch((e) => ({ err: e }));
        need(!a.err, String(a.err));
        const ex = a.exited(), log = a.log();
        await a.stop();
        need(!a.ok && ex && ex.code !== 0 && /BURITI_PORT/.test(log), "exit " + JSON.stringify(ex) + " log " + redact(log).slice(0, 120));
      });
      await rec.step("the web port listens on the loopback interface only (the machine's other address refuses the connection)", async () => {
        const ext = Object.values(os.networkInterfaces()).flat().find((i) => i && i.family === "IPv4" && !i.internal);
        if (!ext) throw new Error("NOT RUN: this machine has no non-loopback IPv4 address");
        const a = await portStart(mk("fr-h5"), mk("fr-k5"));
        try {
          const r = await new Promise((res) => { const s = net.connect({ host: ext.address, port: a.port, timeout: 5000 }, () => { s.destroy(); res("connected"); }); s.on("error", (e) => res(e.code || "error")); s.on("timeout", () => { s.destroy(); res("timeout"); }); });
          need(r !== "connected", "the program answered on " + ext.address.replace(/\d+$/, "x"));
          return "another interface of this machine: " + r;
        } finally { await a.stop(); }
      });
    }

    // ------------------------------------------------------------------------------------------------ soak
    if (want("soak")) await soak(R, sec("soak", "tiny catalog models: N chat requests, RSS, swaps by name, idle unload"), { exe, opts, mk, startOk, redact, secrets });
  } catch (e) {
    R.notes.push("unexpected error: " + redact((e && e.stack) || e).slice(0, 500));
  }
  return finish(R, out, temps, servers, apps, redact);
}

// ------------------------------------------------------------------------------------------------------------------ the soak
async function soak(R, rec, { exe, opts, mk, startOk, redact, secrets }) {
  // `--minutes M` (M > 0): the requests go on for M minutes instead of a fixed count (the long round, D507); N becomes the count that was done
  let N = opts.requests;
  const EVERY = opts.sampleEvery, MIN = opts.minutes > 0 ? opts.minutes : 0;
  const home = mk("fr-soak-home");
  const kd = mk("fr-soak-key");
  const a = await startOk({ exe, home, keyFile: path.join(kd, "Buriti", "key.bin"), env: {} });
  const F = R.sections.soak.facts;
  F.requests_planned = N; F.sample_every = EVERY;
  let key = "";
  try { key = fs.readFileSync(path.join(kd, "Buriti", "api-key.txt"), "utf8").trim(); secrets.push(key); } catch (_) {}
  const models = [];
  try {
    await rec.step("the smallest non-thinking native chat model and two more tiny ones are picked from the catalog and downloaded by the program (SHA-256 checked by the program)", async () => {
      const c = await a.json("GET", "/api/catalog");
      need(c.status === 200 && Array.isArray(c.j.entries), "catalog status " + c.status);
      const ok = c.j.entries.filter((e) => e.native && !e.embedding && !e.rerank && !e.vision && !e.audio && !e.translation && (e.parts || 1) === 1 && e.size > 0).sort((x, y) => x.size - y.size);
      const first = ok.find((e) => !e.thinking);
      need(first, "no native chat model without thinking");
      const picks = [first, ...ok.filter((e) => e.id !== first.id).slice(0, 2)];
      need(picks.length === 3, "fewer than 3 tiny models");
      const t0 = Date.now();
      for (const m of picks) {
        const r = await a.json("POST", "/api/catalog/download", { id: m.id });
        need(r.status === 200, m.id + ": download refused " + r.status + " " + (L.codeOf(r.text) || ""));
        let lastLog = 0;
        const p = await L.waitDownload(a, m.id, { timeoutMs: (opts.downloadTimeoutMin || 25) * 60000, pollMs: 1000, onPoll: (x) => { if (Date.now() - lastLog > 30000) { lastLog = Date.now(); console.log("  [download] " + m.id + " " + x.done + "/" + x.total + " " + x.state); } } });
        need(p.state === "done", m.id + ": state " + p.state + " " + redact(L.enOf(p.message || "")).slice(0, 120));
        const f = path.join(home, "models", m.file);
        need(fs.existsSync(f) && fs.statSync(f).size === m.size, m.id + ": file missing or wrong size");
        models.push({ id: m.id, file: m.file, size: m.size, thinking: !!m.thinking });
      }
      F.models = models.map((m) => ({ id: m.id, size_bytes: m.size, thinking: m.thinking }));
      return `${models.map((m) => m.id).join(", ")} in ${Math.round((Date.now() - t0) / 1000)} s (noisy)`;
    });
    if (models.length !== 3) { rec.skip("requests, swaps, idle", "the models were not downloaded"); return; }
    const [A, B, C] = models;
    const setModel = async (m, extra) => {
      const cur = await a.json("GET", "/api/settings");
      const r = await a.json("PUT", "/api/settings", { ...cur.j, engine_kind: "native", model: m.file, model_path: "", ...(extra || {}) });
      need(r.status === 200, "settings status " + r.status + " " + redact(r.text).slice(0, 100));
    };
    const waitState = async (want, ms) => { const t0 = Date.now(); let s = ""; while (Date.now() - t0 < ms) { const st = await a.json("GET", "/api/engine/status"); s = st.j ? st.j.state : ""; if (s === want || s === "error") break; await sleep(500); } return s; };
    const ready = await rec.step("own engine selected with the first model, started and ready", async () => {
      await setModel(A, { idle_unload: "never" });
      const t0 = Date.now();
      await a.json("POST", "/api/engine/start");
      const s = await waitState("ready", 300000);
      need(s === "ready", "state " + s);
      F.engine_ready_seconds_noisy = Math.round((Date.now() - t0) / 100) / 10;
      return `ready in ${F.engine_ready_seconds_noisy} s (noisy)`;
    });
    if (!ready) { rec.skip("requests, swaps, idle", "the engine did not start"); return; }
    const sample = (label, requests, into) => {
      const b = rssBytes(a.pid);
      const row = { label, requests, rss_mib: b === null ? null : Math.round(b / 104857.6) / 10, ...memSplit(a.pid) };
      into.push(row);
      return row;
    };
    const rss = [];
    const prompts = ["Say hello.", "Name a color.", "What is 2+2?", "Write one short sentence about rain.", "Give a word that rhymes with cat.", "Count to three."];
    const oneRequest = async (i, model) => {
      const prompt = prompts[i % prompts.length] + " (" + i + ")";
      if (i % 2 === 0) {
        const r = await a.json("POST", "/v1/chat/completions", { model: model || undefined, messages: [{ role: "user", content: prompt }], max_tokens: 12, temperature: 0, stream: false }, { auth: false, key, timeoutMs: 600000 });
        if (r.status !== 200 || !r.j || !r.j.choices || !r.j.choices[0]) return { ok: false, why: "v1 status " + r.status + " " + (r.j && r.j.error ? r.j.error.code : "") };
        const m = r.j.choices[0].message || {};
        return { ok: String((m.content || "") + (m.reasoning_content || "")).length > 0, why: "empty answer" };
      }
      const r = await a.call("POST", "/api/chat", { messages: [{ role: "user", content: prompt }], max_tokens: 12, temperature: 0 }, { timeoutMs: 600000 });
      if (r.status !== 200) return { ok: false, why: "chat status " + r.status };
      const t = await r.text();
      return { ok: /"(content|reasoning_content)":"[^"]/.test(t) || /data: \{/.test(t), why: "no content in the stream" };
    };
    // the requests, 2 at a time
    const done = { ok: 0, failed: 0, reasons: {} };
    await rec.step(`${N} chat requests, 2 at a time (half through /api/chat streaming, half through /v1 with the key), RSS sampled every ${EVERY}`, async () => {
      sample("start (model ready, before any request)", 0, rss);
      let next = 0, finished = 0, nextSample = EVERY, nextProbe = 400, probing = false;
      const t0 = Date.now();
      // a fixed prompt at temperature 0, asked again every 400 requests: the answer must stay byte for byte the same (long round only)
      const probe = { ref: null, n: 0, bad: 0, errors: 0 };
      const probeOnce = async () => {
        try {
          const r = await a.json("POST", "/v1/chat/completions", { messages: [{ role: "user", content: "Name three colors." }], max_tokens: 16, temperature: 0, stream: false }, { auth: false, key, timeoutMs: 600000 });
          const m = r.status === 200 && r.j && r.j.choices && r.j.choices[0] ? r.j.choices[0].message || {} : null;
          if (!m) { probe.errors++; return; }
          const txt = String((m.content || "") + (m.reasoning_content || ""));
          probe.n++;
          if (probe.ref === null) probe.ref = txt; else if (txt !== probe.ref) probe.bad++;
        } catch (e) { probe.errors++; }
      };
      const lat = [];
      const worker = async () => {
        for (;;) {
          const i = next++;
          if (MIN > 0 ? Date.now() >= t0 + MIN * 60000 : i >= N) return;
          const t = Date.now();
          let r;
          try { r = await oneRequest(i); } catch (e) { r = { ok: false, why: "exception " + redact(e.message).slice(0, 60) }; }
          lat.push(Date.now() - t);
          if (r.ok) done.ok++; else { done.failed++; done.reasons[r.why] = (done.reasons[r.why] || 0) + 1; }
          finished++;
          if (finished >= nextSample) { nextSample += EVERY; sample(`after ${finished} requests`, finished, rss); }
          if (MIN > 0 && finished >= nextProbe && !probing) { probing = true; nextProbe += 400; await probeOnce(); probing = false; }
        }
      };
      if (MIN > 0) await probeOnce(); // the reference answer, before the load
      await Promise.all([worker(), worker()]);
      if (MIN > 0) { N = finished; await probeOnce(); F.determinism = { probes: probe.n, mismatches: probe.bad, probe_errors: probe.errors, reference: probe.ref, minutes: MIN }; need(probe.bad === 0 && probe.n >= 2, `the fixed prompt gave another answer ${probe.bad} time(s) in ${probe.n} probes (${probe.errors} probe errors)`); }
      if (rss[rss.length - 1].requests === N) rss[rss.length - 1].label = "end of the requests"; else sample("end of the requests", N, rss);
      lat.sort((x, y) => x - y);
      F.requests = { planned: N, ok: done.ok, failed: done.failed, failure_reasons: done.reasons, wall_seconds_noisy: Math.round((Date.now() - t0) / 1000), latency_ms_noisy: { median: lat[lat.length >> 1], p95: lat[Math.floor(lat.length * 0.95)], max: lat[lat.length - 1] } };
      need(done.failed === 0, `${done.failed} of ${N} requests failed: ${JSON.stringify(done.reasons)}`);
      return `${done.ok} of ${N} answered, median ${F.requests.latency_ms_noisy.median} ms (noisy)`;
    });
    F.rss_samples = rss;
    F.rss_judgement = judgeRss(rss);
    await rec.step("RSS over the requests (numbers and slope; labelled noise)", async () => {
      const pts = rss.filter((x) => typeof x.rss_mib === "number");
      need(pts.length >= 2, "RSS could not be read on this platform");
      return `${pts.map((p) => p.requests + ":" + p.rss_mib).join(" ")} MiB; slope ${F.rss_judgement.slope_mib_per_100_requests} MiB per 100 requests; ${F.rss_judgement.verdict}`;
    });
    // swaps by name through /v1
    const swaps = [];
    await rec.step("model swaps BY NAME through /v1 (A, B, C, A, B): every one answers, /v1/models lists all, the choice is saved, RSS after each", async () => {
      const seq = [A, B, C, A, B];
      for (const m of seq) {
        const t0 = Date.now();
        const r = await a.json("POST", "/v1/chat/completions", { model: m.file, messages: [{ role: "user", content: "Say hello." }], max_tokens: 8, temperature: 0 }, { auth: false, key, timeoutMs: 600000 });
        const sec = Math.round((Date.now() - t0) / 100) / 10;
        const msg = r.j && r.j.choices && r.j.choices[0] && r.j.choices[0].message;
        const row = { model: m.id, status: r.status, seconds_noisy: sec, answer_chars: msg ? String((msg.content || "") + (msg.reasoning_content || "")).length : 0 };
        const x = rssBytes(a.pid);
        row.rss_mib = x === null ? null : Math.round(x / 104857.6) / 10;
        Object.assign(row, memSplit(a.pid));
        swaps.push(row);
        need(r.status === 200 && row.answer_chars > 0, `${m.id}: status ${r.status} ${r.j && r.j.error ? r.j.error.code : ""}`);
      }
      const list = await a.json("GET", "/v1/models", undefined, { auth: false, key });
      need(list.status === 200 && list.j.data.length >= 3, "models listed: " + (list.j && list.j.data && list.j.data.length));
      const loaded = list.j.data.filter((d) => d.buriti_loaded !== false).map((d) => d.id);
      const saved = JSON.parse(fs.readFileSync(path.join(home, "settings.json"), "utf8"));
      need(saved.model === B.file, "settings.json model is " + saved.model + ", the last swap was " + B.file);
      F.swaps = swaps;
      return `${swaps.map((s) => `${s.model} ${s.seconds_noisy}s ${s.rss_mib}MiB`).join(" | ")}; ${loaded.length} loaded name(s) listed first; the last choice is in settings.json`;
    });
    // requests after the swaps: the program still answers
    await rec.step("50 more requests after the swaps (the swaps did not break the engine)", async () => {
      let bad = 0;
      for (let i = 0; i < 50; i += 2) {
        const r = await Promise.all([oneRequest(1000 + i), oneRequest(1001 + i)]);
        bad += r.filter((x) => !x.ok).length;
      }
      sample("after the swaps and 50 more requests", N + 50, rss);
      need(bad === 0, bad + " of 50 failed");
    });
    // idle unload
    await rec.step("idle unload (D85): with 1 minute set, the engine sleeps by itself, RSS falls, and the next request wakes it", async () => {
      await setModel(B, { idle_unload: "1", idle_models: {} });
      await a.json("POST", "/api/engine/start");
      need((await waitState("ready", 300000)) === "ready", "the engine did not come back");
      const before = rssBytes(a.pid);
      const splitBefore = memSplit(a.pid);
      const t0 = Date.now();
      const s = await waitState("sleeping", 180000);
      const sleptAfter = Math.round((Date.now() - t0) / 1000);
      need(s === "sleeping", "state after " + Math.round((Date.now() - t0) / 1000) + " s: " + s);
      await sleep(2000);
      const after = rssBytes(a.pid);
      const splitAsleep = memSplit(a.pid);
      // macOS gives freed pages back late: a second reading, still asleep, before the wake-up request.
      await sleep(28000);
      const later = rssBytes(a.pid);
      const w0 = Date.now();
      const r = await oneRequest(7);
      need(r.ok, "the request after sleeping failed: " + r.why);
      const back = (await a.json("GET", "/api/engine/status")).j.state;
      need(back === "ready", "state after waking: " + back);
      F.idle = { rss_mib_asleep_30s: later === null ? null : Math.round(later / 104857.6) / 10, split_before: splitBefore, split_asleep: splitAsleep, slept_after_seconds_noisy: sleptAfter, rss_mib_before: before === null ? null : Math.round(before / 104857.6) / 10, rss_mib_asleep: after === null ? null : Math.round(after / 104857.6) / 10, wake_and_answer_seconds_noisy: Math.round((Date.now() - w0) / 100) / 10 };
      return `slept after ~${F.idle.slept_after_seconds_noisy} s; RSS ${F.idle.rss_mib_before} -> ${F.idle.rss_mib_asleep} MiB asleep (${F.idle.rss_mib_asleep_30s} after 30 s); woke and answered in ${F.idle.wake_and_answer_seconds_noisy} s`;
    });
    await rec.step("a model with its own keep-loaded time `never` (idle_models, D146) is NOT unloaded while the global limit is 1 minute", async () => {
      await setModel(B, { idle_unload: "1", idle_models: { [B.file]: "never" } });
      await a.json("POST", "/api/engine/start");
      need((await waitState("ready", 300000)) === "ready", "the engine did not start");
      await sleep(95000);
      const s = (await a.json("GET", "/api/engine/status")).j.state;
      need(s === "ready", "state after 95 s without requests: " + s);
      return "still ready after 95 s idle";
    });
  } finally { await a.stop(); }
}

async function finish(R, out, temps, servers, apps, redact) {
  for (const a of apps) { try { await a.stop(); } catch (_) {} }
  for (const s of servers) { try { await s.close(); } catch (_) {} }
  for (const d of temps) L.rmrf(d);
  let passed = 0, failed = 0, skipped = 0;
  for (const s of Object.values(R.sections)) for (const x of s.steps) { if (x.ok === true) passed++; else if (x.ok === false) failed++; else skipped++; }
  R.summary = { passed, failed, skipped };
  R.notes.push("One run on a shared runner: timings and RSS are noisy and are NOT a speed or memory claim. The tokens, the API key and every temporary path are redacted.");
  const body = redact(JSON.stringify(R, null, 1));
  fs.writeFileSync(path.join(out, "firstrun.json"), body + "\n");
  return R;
  function noop() {}
}

async function main() {
  const exe = arg("bin", process.env.BURITI_BIN || path.join("target", "release", process.platform === "win32" ? "buriti.exe" : "buriti"));
  const R = await run({ exe, out: arg("out", process.env.BURITI_CI_OUT || "ci-out"), only: arg("only", ""), requests: +arg("requests", "300"), minutes: +arg("minutes", "0"), sampleEvery: +arg("sample-every", "50"), downloadTimeoutMin: +arg("download-timeout-min", "25") });
  console.log(JSON.stringify({ binary: R.binary, summary: R.summary }));
  for (const [name, s] of Object.entries(R.sections)) {
    console.log("== " + name);
    for (const x of s.steps) console.log((x.ok === true ? "PASS " : x.ok === false ? "FAIL " : "SKIP ") + x.name + (x.detail ? "  " + x.detail : ""));
  }
  for (const n of R.notes) console.log("note: " + n);
  process.exit(R.summary && R.summary.failed ? 1 : 0);
}

if (require.main === module) main().catch((e) => { console.error("firstrun-validate failed: " + e.message); process.exit(1); });

// The start-up output says, when the preferred port is busy: "Warning: Port 8421 is busy; Buriti uses 8422. ..." (English since
// 2026-12-06; before that "Aviso: ..."). The check used to look only for the Portuguese word and failed on all three platforms of
// the 0.5.2 run (D195 round) although the program was right. Both wordings are accepted, and the port must be the one asked about.
function portBusyWarning(log, port) {
  const text = String(log || "");
  return new RegExp(String.raw`(^|\n)\s*(Warning|Aviso)\b[^\n]*\b${port}\b`).test(text);
}

module.exports = { judgePrivateModes, portBusyWarning, run, rssBytes, slope, judgeRss, SCHEMA, kbLine, parseStatusSplit, parseSmapsRollup, memSplit };
