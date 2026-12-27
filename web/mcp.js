// MCP servers (a64, ROADMAP 86): the card in Settings that lists servers of tools, starts and stops them, decides about every tool and tries one by hand.
// Routes: /api/mcp (src/mcp/api.rs), owner only, so the card is hidden on a device of the network. What a server says (names, descriptions, results) is
// text written by a stranger: it is shown only as text, all DOM is built with h() and never from HTML. A program is started only after a dialog that shows
// exactly what runs. Accessibility: real buttons and labels, native <dialog>, results through announce(), and nothing is redrawn without a change.
(function () {
  "use strict";
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);

  // ---------- pure helpers (checked by tools/mcp.test.js)
  const lines = (s) => String(s || "").split(/\r?\n/).filter((l) => l.trim() !== "");
  // one argument per line, exactly as typed (no quotes, no splitting: what is shown in the confirmation is what the program gets)
  const parseArgs = (s) => lines(s);
  // `NAME=value` or `Name: value` per line -> {map} or {bad: the line number}
  function parsePairs(s, sep) {
    const map = {};
    const all = String(s || "").split(/\r?\n/);
    for (let i = 0; i < all.length; i++) {
      if (!all[i].trim()) continue;
      const at = all[i].indexOf(sep);
      const k = at < 0 ? "" : all[i].slice(0, at).trim();
      if (!k || Object.prototype.hasOwnProperty.call(map, k)) return { bad: i + 1 };
      map[k] = sep === ":" ? all[i].slice(at + 1).trim() : all[i].slice(at + 1);
    }
    return { map };
  }
  // what the form sends: {body} or {error: [key, values]}
  function addBody(f) {
    if (f.kind === "http") {
      const h = parsePairs(f.headers, ":");
      if (h.bad) return { error: ["mcp_bad_header", { n: h.bad }] };
      return { body: { name: f.name, kind: "http", url: String(f.url || "").trim(), headers: h.map } };
    }
    const e = parsePairs(f.env, "=");
    if (e.bad) return { error: ["mcp_bad_env", { n: e.bad }] };
    return { body: { name: f.name, kind: "stdio", program: String(f.program || "").trim(), args: parseArgs(f.args), env: e.map } };
  }
  const PERMS = ["off", "ask", "always"];
  const STATES = { off: "mcp_state_off", starting: "mcp_state_starting", on: "mcp_state_on", ended: "mcp_state_ended" };
  const stateKey = (s) => STATES[s && s.state] || "mcp_state_off";
  const WHY = ["name", "twice", "many", "schema_kind", "schema_big", "schema_deep", "schema_text", "schema_ref", "schema_header"];
  const whyKey = (w) => (WHY.includes(w) ? "mcp_why_" + w : "mcp_why_name");
  // the fields of the try form: simple values at the top level of the schema; anything else is written as JSON (null)
  function fieldsOf(schema) {
    const p = schema && schema.properties, req = Array.isArray(schema && schema.required) ? schema.required : [];
    if (!p || typeof p !== "object") return [];
    const out = [];
    for (const name of Object.keys(p)) {
      const s = p[name] || {};
      const type = Array.isArray(s.enum) && s.enum.every((x) => typeof x === "string") ? "enum" : s.type;
      if (!["string", "integer", "number", "boolean", "enum"].includes(type)) return null;
      out.push({ name, type, options: type === "enum" ? s.enum : null, required: req.includes(name), about: typeof s.description === "string" ? s.description : "" });
    }
    return out.length > 20 ? null : out;
  }
  // the values of the form -> {args} or {error}. An empty field that is not required is left out.
  function argsOf(fields, values) {
    const args = {};
    for (const f of fields) {
      const v = values[f.name];
      if (f.type === "boolean") { if (v === "true" || v === "false") args[f.name] = v === "true"; else if (f.required) return { error: ["mcp_try_missing", { name: f.name }] }; continue; }
      if (v == null || v === "") { if (f.required) return { error: ["mcp_try_missing", { name: f.name }] }; continue; }
      if (f.type === "integer" || f.type === "number") {
        const n = Number(v);
        if (!Number.isFinite(n) || !String(v).trim() || (f.type === "integer" && !Number.isInteger(n))) return { error: ["mcp_try_number", { name: f.name }] };
        args[f.name] = n;
      } else args[f.name] = v;
    }
    return { args };
  }
  function argsOfJson(s) {
    try { const v = JSON.parse(String(s).trim() || "{}"); if (v && typeof v === "object" && !Array.isArray(v)) return { args: v }; } catch {}
    return { error: ["mcp_try_json_bad", {}] };
  }
  // the warnings of the confirmation: [key, values], the one that counts for every program first
  function warnings(c) {
    const w = [["mcp_c_warn", {}]];
    if (c.runner) w.push(["mcp_c_runner", { runner: c.runner }]);
    if (c.arg_files && c.arg_files.length) w.push(["mcp_c_files", { files: c.arg_files.join(", ") }]);
    return w;
  }
  const codeOf = (e) => { try { return JSON.parse(e && e.message).code || ""; } catch { return ""; } };
  window.mcpPure = { parseArgs, parsePairs, addBody, stateKey, whyKey, fieldsOf, argsOf, argsOfJson, warnings, codeOf, WHY, PERMS };

  const card = typeof document !== "undefined" && document.getElementById("mcp-card");
  if (!card) return;
  if (!["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) { card.hidden = true; return; }

  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || "";
  const say = (m) => { if (m) announce(m); };
  const at = (id, p) => "/mcp/servers/" + encodeURIComponent(id) + p;
  let D = null, SIG = "", OPEN = false;
  const BUSY = {}; // server id -> the button that is working
  const ERR = {}; // server id -> the last error of an action
  const R = {};
  const btn = (key, id, on, o) => { const b = h("button", Object.assign({ type: "button", class: "btn sec sm", id }, o || {}), T(key)); b.onclick = on; return b; };

  // ---------- the parts that stay (texts follow the language without losing what was typed)
  function build() {
    R.title = h("h3", { style: "margin-top:0" });
    R.intro = h("p", { class: "hint", id: "mcp-intro" });
    R.box = h("input", { type: "checkbox", id: "mcp-on", "aria-describedby": "mcp-intro" });
    R.box.onchange = () => toggle(R.box.checked);
    R.boxL = h("span", {});
    R.err = h("p", { class: "hint", id: "mcp-err", role: "alert" });
    R.list = h("div", { id: "mcp-list", role: "group", "aria-labelledby": "mcp-title" });
    R.title.setAttribute("id", "mcp-title");
    R.add = h("button", { type: "button", class: "btn sec", id: "mcp-add", "aria-expanded": "false", "aria-controls": "mcp-form" });
    R.add.onclick = () => showForm(!OPEN);
    buildForm();
    card.replaceChildren(R.title, h("label", { class: "check" }, R.box, " ", R.boxL), R.intro, R.err, R.list, R.add, R.form);
    texts();
  }

  function field(key, id, el, hintKey) {
    const l = h("label", { for: id }), hint = hintKey ? h("p", { class: "hint", id: id + "-h" }) : null;
    el.setAttribute("id", id);
    if (hint) el.setAttribute("aria-describedby", id + "-h");
    R.texts.push([l, key]); if (hint) R.texts.push([hint, hintKey]);
    return h("div", {}, l, el, hint);
  }
  function buildForm() {
    R.texts = [];
    const off = { spellcheck: "false", autocomplete: "off" };
    const F = (R.f = {
      name: h("input", Object.assign({ type: "text", maxlength: "60" }, off)),
      kind: h("select", {}),
      program: h("input", Object.assign({ type: "text" }, off)), args: h("textarea", Object.assign({ rows: "3" }, off)), env: h("textarea", Object.assign({ rows: "2" }, off)),
      url: h("input", Object.assign({ type: "text", inputmode: "url" }, off)), headers: h("textarea", Object.assign({ rows: "2" }, off)),
    });
    for (const [v, k] of [["stdio", "mcp_kind_program"], ["http", "mcp_kind_http"]]) { const o = h("option", { value: v }); R.texts.push([o, k]); F.kind.append(o); }
    F.kind.value = "stdio";
    F.kind.onchange = kinds;
    R.isProgram = h("div", {}, field("mcp_program", "mcp-program", F.program, "mcp_program_hint"), field("mcp_args", "mcp-args", F.args, "mcp_args_hint"), field("mcp_env", "mcp-env", F.env, "mcp_env_hint"));
    R.isHttp = h("div", {}, field("mcp_url", "mcp-url", F.url, "mcp_url_hint"), field("mcp_headers", "mcp-headers", F.headers, "mcp_headers_hint"));
    R.formErr = h("p", { class: "hint", id: "mcp-form-err", role: "alert" });
    R.save = h("button", { type: "button", class: "btn", id: "mcp-save" }); R.texts.push([R.save, "mcp_save"]);
    R.save.onclick = save;
    R.form = h("div", { id: "mcp-form", role: "group", "aria-labelledby": "mcp-add", hidden: "" },
      field("mcp_name", "mcp-name", F.name), field("mcp_kind", "mcp-kind", F.kind), R.isProgram, R.isHttp, R.formErr, R.save);
    kinds();
  }
  function kinds() { const web = R.f.kind.value === "http"; R.isHttp.hidden = !web; R.isProgram.hidden = web; }
  function showForm(on) {
    OPEN = on; R.form.hidden = !on; R.add.setAttribute("aria-expanded", String(on)); R.add.textContent = T(on ? "mcp_add_close" : "mcp_add");
    if (on) R.f.name.focus();
  }
  function texts() {
    R.title.textContent = T("mcp_title"); R.boxL.textContent = T("mcp_on"); R.intro.textContent = T("mcp_intro");
    R.add.textContent = T(OPEN ? "mcp_add_close" : "mcp_add");
    for (const [el, k] of R.texts) el.textContent = T(k);
  }

  // ---------- the list
  function paint() {
    const sig = JSON.stringify([LANG, D, BUSY, ERR]);
    if (sig === SIG) return; // nothing changed: the keyboard focus stays where it is
    SIG = sig;
    const kept = document.activeElement && document.activeElement.id;
    R.box.checked = !!(D && D.enabled);
    R.box.disabled = !D || !!D.error;
    if (D) R.err.textContent = D.error ? errText({ message: D.error }) : "";
    const all = (D && D.servers) || [];
    R.list.replaceChildren(...(all.length ? all.map(server) : [h("p", { class: "hint" }, T("mcp_none"))]));
    const el = kept && kept.startsWith("mcp-") && document.getElementById(kept);
    if (el && el !== document.activeElement && !el.disabled) el.focus();
  }

  function server(s) {
    const id = "mcp-s-" + s.id, busy = BUSY[s.id], up = s.state === "on", starting = busy === "start" || s.state === "starting";
    const what = s.kind === "http" ? [s.url].concat(s.header_names) : [s.program].concat(s.args);
    const row = h("div", { class: "row" });
    if (up || starting) row.append(btn("mcp_stop", id + "-stop", () => act(s, "stop", "mcp_said_stopped")));
    else row.append(btn("mcp_start", id + "-start", () => start(s), D.enabled ? {} : { disabled: "", "aria-describedby": id + "-need" }));
    if (up) row.append(btn("mcp_refresh", id + "-refresh", () => act(s, "refresh", "mcp_said_refreshed")));
    if (!starting) row.append(btn("mcp_remove", id + "-remove", () => remove(s)));
    for (const b of row.children) if (b.setAttribute) b.setAttribute("aria-label", b.textContent + ": " + s.name);
    const kids = [h("h4", { id, style: "margin:0 0 4px" }, s.name), h("p", { class: "hint", id: id + "-state" }, T(starting ? "mcp_state_starting" : stateKey(s)) + (up && s.version ? " " + T("mcp_version", { version: s.version, about: s.about || "?" }) : ""))];
    kids.push(h("p", { class: "hint", style: "overflow-wrap:anywhere" }, h("code", {}, what.join(" "))));
    if (!D.enabled) kids.push(h("p", { class: "hint", id: id + "-need" }, T("mcp_need_on")));
    if (ERR[s.id]) kids.push(h("p", { class: "hint", role: "alert", style: "color:var(--err)" }, ERR[s.id]));
    kids.push(row);
    if (up) kids.push(tools(s, id));
    if (s.tail) kids.push(h("details", {}, h("summary", {}, T("mcp_tail")), h("pre", { style: "white-space:pre-wrap;overflow-wrap:anywhere;max-height:12rem;overflow:auto", tabindex: "0" }, s.tail)));
    return h("div", { role: "group", "aria-labelledby": id, style: "border:1px solid var(--field);border-radius:10px;padding:10px 14px;margin:8px 0" }, kids);
  }

  function tools(s, id) {
    const box = h("div", {}, h("p", {}, T("mcp_tools", { n: s.tools.length })), h("p", { class: "hint" }, T("mcp_tools_hint")));
    s.tools.forEach((x, i) => {
      const tid = id + "-t" + i;
      const sel = h("select", { id: tid, "aria-describedby": tid + "-d" + (x.changed ? " " + tid + "-c" : "") }, PERMS.map((p) => h("option", { value: p }, T("mcp_perm_" + p))));
      sel.value = x.permission;
      sel.onchange = () => permit(s, x, sel.value);
      const go = btn("mcp_try", tid + "-try", () => tryTool(s, x), x.permission === "off" ? { disabled: "" } : {});
      go.setAttribute("aria-label", T("mcp_try") + ": " + x.name);
      box.append(h("div", { style: "border-top:1px solid var(--line);padding:8px 0" },
        h("label", { for: tid }, h("code", {}, x.name)),
        h("p", { class: "hint", id: tid + "-d", style: "white-space:pre-wrap;overflow-wrap:anywhere" }, x.description || T("mcp_no_description")),
        x.changed ? h("p", { id: tid + "-c", style: "color:var(--err)" }, T("mcp_changed")) : null,
        h("div", { class: "row" }, sel, go),
        h("details", {}, h("summary", {}, T("mcp_schema")), h("pre", { style: "white-space:pre-wrap;overflow-wrap:anywhere;max-height:12rem;overflow:auto", tabindex: "0" }, JSON.stringify(x.schema, null, 2)))));
    });
    if (s.skipped && s.skipped.length) box.append(h("p", { class: "hint" }, T("mcp_skipped")), h("ul", {}, s.skipped.map((k) => h("li", {}, h("code", {}, k.name || "?"), ": ", T(whyKey(k.why))))));
    return box;
  }

  // ---------- actions
  async function load() {
    try { D = await (await api("/mcp")).json(); } catch (e) { D = null; SIG = ""; paint(); R.err.textContent = errText(e); return; }
    paint();
  }
  async function toggle(on) {
    try { D = await (await post("/mcp/enabled", { on })).json(); SIG = ""; paint(); say(T(on ? "mcp_said_on" : "mcp_said_off")); }
    catch (e) { await load(); R.err.textContent = errText(e); say(errText(e)); }
  }
  // one POST of a server; its answer is the whole list
  async function act(s, what, said, body) {
    delete ERR[s.id];
    BUSY[s.id] = what; paint();
    let ok = false;
    try { D = await (await post(at(s.id, "/" + what), body || {})).json(); ok = true; } catch (e) { ERR[s.id] = errText(e); }
    if (BUSY[s.id] === what) delete BUSY[s.id];
    if (ok) paint(); else { const m = ERR[s.id]; await load(); say(m); }
    if (ok && said) say(T(said, { name: s.name }));
    return ok;
  }
  async function start(s) {
    if (BUSY[s.id]) return;
    let c;
    try { c = await (await api(at(s.id, "/confirm"))).json(); } catch (e) { ERR[s.id] = errText(e); paint(); say(ERR[s.id]); return; }
    if (!c.confirm || c.agreed) { await act(s, "start", "mcp_said_started"); return; }
    confirmStart(s, c.confirm);
  }
  function permit(s, x, permission) {
    return act(s, "permission", null, { tool: x.name, permission, fingerprint: x.fingerprint }).then((ok) => { if (ok) say(T("mcp_said_perm", { tool: x.name, value: T("mcp_perm_" + permission) })); });
  }

  let dlg = null;
  // a dialog made for one use; closing it removes it and gives the focus back to the button that opened it
  function dialog(id, title, kids, after) {
    if (dlg) dlg.close();
    const head = h("h2", { id: id + "-t", tabindex: "-1" }, title);
    const d = (dlg = h("dialog", { id, "aria-labelledby": id + "-t" }, h("div", { class: "mi" }, head, ...kids.flat())));
    const from = document.activeElement && document.activeElement.id;
    d.onclose = () => { d.remove(); if (dlg === d) dlg = null; if (after) after(); const b = from && document.getElementById(from); if (b) b.focus(); };
    document.body.append(d);
    if (typeof addCloseX === "function") addCloseX(d);
    d.showModal(); head.focus();
    return d;
  }

  function confirmStart(s, c) {
    const code = (x) => h("code", { style: "overflow-wrap:anywhere;white-space:pre-wrap" }, x);
    const part = (key, ...x) => h("div", {}, h("p", { style: "margin-bottom:2px" }, h("strong", {}, T(key))), ...x);
    const yes = h("button", { type: "button", class: "btn", id: "mcp-c-yes" }, T("mcp_c_yes"));
    const no = h("button", { type: "button", class: "btn sec", id: "mcp-c-no" }, T("mcp_c_no"));
    const d = dialog("mcp-confirm", T("mcp_c_title", { name: s.name }), [
      warnings(c).map(([k, v]) => h("p", { style: "border-inline-start:4px solid var(--err);padding-inline-start:10px" }, T(k, v))),
      part("mcp_c_program", code(c.program)),
      c.resolved ? part("mcp_c_resolved", code(c.resolved)) : null,
      part("mcp_c_args", c.args.length ? h("ol", { id: "mcp-c-args" }, c.args.map((a) => h("li", {}, code(a === "" ? "\"\"" : a)))) : h("p", {}, T("mcp_c_none"))),
      part("mcp_c_env", h("p", {}, c.env_names.length ? code(c.env_names.join(", ")) : T("mcp_c_none"))),
      part("mcp_c_sha", code(c.sha256)),
      h("p", { class: "hint" }, T("mcp_c_again")),
      h("div", { class: "row" }, yes, no),
    ]);
    no.onclick = () => d.close(); // nothing starts
    yes.onclick = () => { d.close(); act(s, "start", "mcp_said_started", { consent: c.hash }); };
  }

  function remove(s) {
    const yes = h("button", { type: "button", class: "btn", id: "mcp-r-yes" }, T("mcp_remove")), no = h("button", { type: "button", class: "btn sec" }, T("mcp_c_no"));
    const d = dialog("mcp-rm", T("mcp_rm_title", { name: s.name }), [h("p", {}, T("mcp_rm_text")), h("div", { class: "row" }, yes, no)]);
    no.onclick = () => d.close();
    yes.onclick = () => { d.close(); act(s, "remove", "mcp_said_removed").then((ok) => { if (ok) R.add.focus(); }); };
  }

  function tryTool(s, x) {
    const fields = fieldsOf(x.schema), inputs = {}, kids = [h("p", { class: "hint" }, T("mcp_try_hint", { name: s.name }))];
    const json = h("textarea", { id: "mcp-try-json", rows: "6", spellcheck: "false" });
    json.value = "{}";
    if (fields) {
      if (!fields.length) kids.push(h("p", {}, T("mcp_try_no_fields")));
      fields.forEach((f, i) => {
        const id = "mcp-try-" + i;
        let el;
        if (f.type === "boolean" || f.type === "enum") el = h("select", { id }, [h("option", { value: "" }, "-")].concat((f.options || ["true", "false"]).map((o) => h("option", { value: o }, o))));
        else el = h(f.type === "string" ? "textarea" : "input", f.type === "string" ? { id, rows: "2" } : { id, type: "text", inputmode: "decimal" });
        el.value = "";
        if (f.about) el.setAttribute("aria-describedby", id + "-h");
        inputs[f.name] = el;
        kids.push(h("label", { for: id }, f.name + (f.required ? " (" + T("mcp_try_required") + ")" : "")), el, f.about ? h("p", { class: "hint", id: id + "-h" }, f.about) : null);
      });
    } else kids.push(h("label", { for: "mcp-try-json" }, T("mcp_try_json")), json);
    const out = h("pre", { id: "mcp-try-out", tabindex: "0", hidden: "", style: "white-space:pre-wrap;overflow-wrap:anywhere;max-height:40vh;overflow:auto" });
    const note = h("p", { id: "mcp-try-note", class: "hint" });
    const go = h("button", { type: "button", class: "btn", id: "mcp-try-go" }, T("mcp_try_go")), end = h("button", { type: "button", class: "btn sec", id: "mcp-try-stop", hidden: "" }, T("mcp_try_stop"));
    let ctl = null;
    go.onclick = async () => {
      const vals = {};
      for (const k of Object.keys(inputs)) vals[k] = inputs[k].value;
      const a = fields ? argsOf(fields, vals) : argsOfJson(json.value);
      if (a.error) { note.textContent = T(a.error[0], a.error[1]); say(note.textContent); return; }
      ctl = new AbortController(); go.disabled = true; end.hidden = false; out.hidden = true; note.textContent = T("mcp_try_wait"); say(note.textContent);
      try {
        const r = await (await post(at(s.id, "/call"), { tool: x.name, args: a.args, fingerprint: x.fingerprint }, ctl.signal)).json();
        out.textContent = r.text; out.hidden = false;
        note.textContent = T(r.is_error ? "mcp_try_failed" : "mcp_try_done") + (r.truncated ? " " + T("mcp_try_cut") : "");
      } catch (e) {
        note.textContent = e && e.name === "AbortError" ? T("mcp_try_stopped") : errText(e);
      }
      ctl = null; go.disabled = false; end.hidden = true; say(note.textContent);
    };
    end.onclick = () => { if (ctl) ctl.abort(); };
    kids.push(h("div", { class: "row" }, go, end), note, out);
    // closing the dialog stops the call; the list is read again, because the tool may have changed
    dialog("mcp-try", T("mcp_try_title", { tool: x.name }), kids, () => { if (ctl) ctl.abort(); load(); });
  }

  async function save() {
    const f = {};
    for (const k of Object.keys(R.f)) f[k] = R.f[k].value;
    const b = addBody(f);
    if (b.error) { R.formErr.textContent = T(b.error[0], b.error[1]); return; }
    R.save.disabled = true; R.formErr.textContent = "";
    try {
      await (await post("/mcp/servers", b.body)).json();
      for (const k of Object.keys(R.f)) if (k !== "kind") R.f[k].value = ""; // the tokens do not stay on the page
      showForm(false); await load(); R.add.focus(); say(T("mcp_said_added", { name: b.body.name }));
    } catch (e) { R.formErr.textContent = errText(e); }
    R.save.disabled = false;
  }

  build();
  load();
  window.mcpRefresh = load;
  window.mcpRelang = () => { texts(); SIG = ""; paint(); };
})();
