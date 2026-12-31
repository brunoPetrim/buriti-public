#!/usr/bin/env node
// Survey of the Hugging Face Hub for models that Buriti could add (read-only: public API GET requests, no token, nothing is downloaded).
//
// Usage:  node tools/hf-survey.js [output-folder]      (default: ./hf-survey-out)
//   writes survey.json (every candidate with its fields) and survey.md (tables by category and by class).
//
// What it does: asks the public API (`/api/models`) for lists sorted by trend, downloads and creation date (GGUF text and vision
// models, embeddings and rerankers, MLX, float safetensors, image generation, speech recognition and synthesis), reads the fields the
// API itself returns (`gguf.architecture`, `gguf.total`, `config.model_type`, `safetensors.total`, tags, base model, licence), drops what
// the program already has (the repositories named in src/**/*.rs), and sorts each candidate into a class:
//   A  = the own engine already runs the architecture (a catalog entry and a comparison with llama.cpp are what is missing)
//   B? = an architecture close to one the engine runs (small adaptation, INFERRED from knowledge of the families, to be checked)
//   C  = a new architecture or a new kind of model (work in the engine)
//   D  = too big for the project's audience (estimated Q4_K_M above about 10 GB); the architecture class is still shown
// Limits (also written in the report): popularity is not quality; the estimates of size come from the parameter count (about 0.6 GB per
// billion parameters at Q4_K_M) and are NOT the real file size; the architecture list of the engine is the one in this file and a
// check warns when it drifts from src/native/model.rs; nothing here proves that a model runs correctly.
// The only network use is GET requests to huggingface.co with a generic User-Agent; no personal data is sent.
"use strict";
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.resolve(process.argv[2] || path.join(process.cwd(), "hf-survey-out"));
const API = "https://huggingface.co/api/models";
const EXPAND = ["downloads", "likes", "createdAt", "lastModified", "tags", "pipeline_tag", "library_name", "gated", "baseModels", "trendingScore", "gguf", "safetensors", "config"];
const NOW = new Date();

// architectures (GGUF `general.architecture`) that the own engine loads: the err_arch message of src/native/model.rs, plus the encoders and glm4 (GLM-OCR)
const ENGINE = new Set(["qwen2", "qwen3", "qwen3vl", "qwen35", "qwen35moe", "qwen3next", "qwen4exp", "llama", "gemma2", "gemma3", "phi3", "starcoder2", "olmoe", "granitemoe", "qwen3moe", "gpt-oss", "mistral3", "deepseek2", "laguna", "glm-dsa", "glm5-next", "glm4", "hunyuan-dense", "mellum", "aion", "minicpm5_moe", "bert", "gemma-embedding"]);
// close to a supported architecture (INFERRED from the shape of the families; each must be checked against the llama.cpp graph before work starts)
const NEAR = {
  granite: "Llama graph with four scalar multipliers (embedding, residual, attention, logits)",
  olmo2: "Llama-like with norms after the blocks and Q/K norm over the whole projection",
  smollm3: "Llama graph with some layers without positional encoding",
  exaone: "Llama-like",
  exaone4: "Llama-like with sliding-window layers and Q/K norm",
  internlm2: "Llama-like with a fused QKV projection",
  gemma4: "in progress (agent g4, 2026-12-13)",
  "qwen2moe": "Qwen2 with a MoE block and a shared expert",
  arcee: "Llama-like with a squared-ReLU feed-forward",
  glm4moe: "GLM-4 with a MoE block",
};
// HF `model_type` (config.json) -> GGUF architecture name, for the float safetensors lists
const MT = { llama: "llama", mistral: "llama", qwen2: "qwen2", qwen3: "qwen3", qwen3_moe: "qwen3moe", qwen3_next: "qwen3next", qwen3_5: "qwen35", qwen3_5_moe: "qwen35moe", gemma2: "gemma2", gemma3: "gemma3", gemma3_text: "gemma3", gemma4: "gemma4", phi3: "phi3", starcoder2: "starcoder2", olmoe: "olmoe", granitemoe: "granitemoe", gpt_oss: "gpt-oss", mistral3: "mistral3", deepseek_v2: "deepseek2", deepseek_v3: "deepseek2", qwen3_vl: "qwen3vl", granite: "granite", olmo2: "olmo2", smollm3: "smollm3", exaone: "exaone", exaone4: "exaone4", internlm2: "internlm2", qwen2_moe: "qwen2moe", glm4: "glm4", glm4_moe: "glm4moe", bert: "bert", xlm_roberta: "bert", nemotron_h: "nemotron_h", hunyuan_v1_dense: "hunyuan-dense", mellum: "mellum", minicpm5_moe: "minicpm5_moe" };

const LISTS = [
  { id: "gguf-text-trending", title: "GGUF text models, trending", kind: "text", q: { filter: "gguf", pipeline_tag: "text-generation", sort: "trendingScore" }, pages: 3 },
  { id: "gguf-text-downloads", title: "GGUF text models, most downloaded", kind: "text", q: { filter: "gguf", pipeline_tag: "text-generation", sort: "downloads" }, pages: 3 },
  { id: "gguf-text-new", title: "GGUF text models, newest (with at least a few downloads)", kind: "text", q: { filter: "gguf", pipeline_tag: "text-generation", sort: "createdAt" }, pages: 4, minDownloads: 300 },
  { id: "gguf-vlm", title: "GGUF vision-language models, trending", kind: "vlm", q: { filter: "gguf", pipeline_tag: "image-text-to-text", sort: "trendingScore" }, pages: 2 },
  { id: "gguf-embed", title: "GGUF embedding models, most downloaded", kind: "embed", q: { filter: "gguf", pipeline_tag: "feature-extraction", sort: "downloads" }, pages: 1 },
  { id: "gguf-rerank", title: "GGUF rerankers, most downloaded", kind: "embed", q: { filter: "gguf", pipeline_tag: "text-ranking", sort: "downloads" }, pages: 1 },
  { id: "mlx-text", title: "MLX text models, trending", kind: "mlx", q: { filter: "mlx", pipeline_tag: "text-generation", sort: "trendingScore" }, pages: 2 },
  { id: "st-text", title: "Float safetensors text models, trending", kind: "st", q: { filter: "safetensors", pipeline_tag: "text-generation", sort: "trendingScore" }, pages: 3 },
  { id: "image-gen", title: "Image generation, trending", kind: "image", q: { pipeline_tag: "text-to-image", sort: "trendingScore" }, pages: 3 },
  { id: "asr", title: "Speech recognition, trending", kind: "asr", q: { pipeline_tag: "automatic-speech-recognition", sort: "trendingScore" }, pages: 2 },
  { id: "tts", title: "Speech synthesis, trending", kind: "tts", q: { pipeline_tag: "text-to-speech", sort: "trendingScore" }, pages: 2 },
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function get(url) {
  for (let i = 0; i < 6; i++) {
    let r;
    try { r = await fetch(url, { headers: { "User-Agent": "buriti-survey/1" } }); } catch (e) { await sleep(1500 * (i + 1)); continue; }
    if (r.status === 429 || r.status >= 500) { await sleep(3000 * (i + 1)); continue; }
    if (!r.ok) throw new Error(`HTTP ${r.status} for ${url}`);
    const link = r.headers.get("link");
    const next = link && (link.match(/<([^>]+)>;\s*rel="next"/) || [])[1];
    return { data: await r.json(), next: next || null };
  }
  throw new Error("gave up on " + url);
}
function listUrl(q) {
  const p = new URLSearchParams({ ...q, direction: "-1", limit: "100" });
  for (const e of EXPAND) p.append("expand[]", e);
  return `${API}?${p.toString()}`;
}

// ---- what the program already has: every huggingface.co/<org>/<repo> named in src
function walk(dir, out = []) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else if (p.endsWith(".rs")) out.push(p);
  }
  return out;
}
const have = new Set();
for (const f of walk(path.join(ROOT, "src"))) {
  const s = fs.readFileSync(f, "utf8");
  for (const m of s.matchAll(/huggingface\.co\/([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)/g)) have.add(m[1].toLowerCase());
}
const norm = (id) => {
  let n = (id.split("/")[1] || id).toLowerCase();
  for (const w of ["-gguf", "gguf", "-instruct", "instruct", "-chat", "-it", "-i1", "-mlx", "mlx", "4bit", "8bit", "-bf16", "-fp8", "-awq", "-gptq", "-quantized", "unsloth", "-ud"]) n = n.split(w).join("");
  return n.replace(/[^a-z0-9]/g, "");
};
const haveKeys = new Set([...have].map(norm));

// does the list of architectures above still match the loader? (a warning, not an error)
try {
  const m = fs.readFileSync(path.join(ROOT, "src", "native", "model.rs"), "utf8");
  const missing = [...ENGINE].filter((a) => !["glm4", "hunyuan-dense", "mellum", "aion", "bert", "gemma-embedding"].includes(a) && !m.includes(`"${a}"`));
  if (missing.length) console.error("WARNING: these architectures of the survey list are not named in src/native/model.rs: " + missing.join(", "));
} catch { /* the survey also runs in a tree without the engine sources */ }

function paramsB(m) {
  const g = m.gguf && m.gguf.total;
  const st = m.safetensors && m.safetensors.total;
  const name = (m.id.split("/")[1] || "").replace(/_/g, "-");
  const mm = name.match(/(?:^|[-.])(?:e)?(\d+(?:\.\d+)?)\s*([bBmM])(?![a-z])/g);
  let byName = null;
  if (mm) {
    const v = mm.map((x) => { const t = x.match(/(\d+(?:\.\d+)?)\s*([bBmM])/); return t[2].toLowerCase() === "m" ? +t[1] / 1000 : +t[1]; });
    byName = Math.max(...v);
  }
  const raw = g || st;
  if (raw) return +(raw / 1e9).toFixed(2);
  return byName;
}
const PERMISSIVE = /^(apache-2\.0|mit|bsd|bsd-2-clause|bsd-3-clause|cc-by-4\.0|cc0-1\.0|unlicense|openmdw)/;
function licence(tags) {
  const l = (tags || []).find((t) => t.startsWith("license:"));
  return l ? l.slice(8) : "unknown";
}
function archOf(m, kind) {
  if (m.gguf && m.gguf.architecture) return m.gguf.architecture;
  const mt = m.config && (m.config.model_type || (m.config.architectures || [])[0]);
  if (mt) return MT[mt] || mt;
  if (kind === "image") {
    const t = (m.tags || []).find((x) => x.startsWith("diffusers:"));
    return t ? t.slice(10) : "diffusers?";
  }
  if (kind === "asr") return (m.tags || []).includes("whisper") ? "whisper" : (m.config && m.config.model_type) || "?";
  return "?";
}
function classify(m, kind, arch, pB) {
  if (kind === "image") {
    if (/^StableDiffusionPipeline$|^LCMPipeline$/.test(arch)) return ["B?", "Stable Diffusion 1.x/2.x UNet pipeline: the engine runs SD-Turbo, SDXS and LCM-Dreamshaper"];
    if (/XL/.test(arch)) return ["C", "SDXL-size UNet: heavy for weak machines"];
    return ["C", "a new pipeline (DiT or other): new engine work"];
  }
  if (kind === "asr") return arch === "whisper" ? ["A", "Whisper family: the engine already transcribes"] : ["C", "another speech-recognition architecture"];
  if (kind === "tts") return ["C", "the engine has no speech synthesis yet (ROADMAP: local voice)"];
  if (ENGINE.has(arch)) return ["A", "architecture already in the engine"];
  if (NEAR[arch]) return ["B?", NEAR[arch]];
  if (arch === "?" || arch === "diffusers?") return ["?", "architecture not reported by the API"];
  return ["C", "new architecture"];
}
function tier(estGB) {
  if (estGB == null) return "?";
  if (estGB <= 3) return "4 GB";
  if (estGB <= 6) return "8 GB";
  if (estGB <= 12) return "16 GB";
  if (estGB <= 24) return "32 GB";
  return "bigger";
}
function ageMonths(d) { return (NOW - new Date(d)) / (30.4 * 86400e3); }

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const byKey = new Map(); // base-model key -> best candidate (most downloads)
  const perList = {};
  for (const L of LISTS) {
    perList[L.id] = [];
    let url = listUrl(L.q);
    for (let p = 0; p < L.pages && url; p++) {
      let r;
      try { r = await get(url); } catch (e) { console.error("list failed:", L.id, e.message); break; }
      for (const m of r.data) {
        if (m.private || (L.minDownloads && (m.downloads || 0) < L.minDownloads)) continue;
        perList[L.id].push(m);
      }
      url = r.next;
      await sleep(400);
    }
    console.error(`${L.id}: ${perList[L.id].length} repositories`);
  }
  const cands = [];
  for (const L of LISTS) {
    for (const m of perList[L.id]) {
      const base = (m.baseModels && m.baseModels.models && m.baseModels.models[0] && m.baseModels.models[0].id) || m.id;
      const key = L.kind + ":" + norm(base);
      const arch = archOf(m, L.kind);
      const pB = paramsB(m);
      const est = pB != null && ["text", "vlm", "mlx", "st"].includes(L.kind) ? +(pB * 0.6).toFixed(1) : null;
      const [cls0, note] = classify(m, L.kind, arch, pB);
      const inCat = have.has(m.id.toLowerCase()) || haveKeys.has(norm(base)) || haveKeys.has(norm(m.id));
      const c = { list: L.id, kind: L.kind, repo: m.id, base: base, arch, params_b: pB, est_q4_gb: est, tier: tier(est), class: inCat ? "in catalog" : cls0, class_arch: cls0, note, licence: licence(m.tags), permissive: PERMISSIVE.test(licence(m.tags)), gated: !!m.gated, created: (m.createdAt || "").slice(0, 10), downloads: m.downloads || 0, likes: m.likes || 0, trend: m.trendingScore || 0, langs: (m.tags || []).filter((t) => t.startsWith("language:")).map((t) => t.slice(9)).slice(0, 12) };
      c.score = +(Math.log10(c.downloads + 10) + 0.5 * Math.log10(c.likes + 10) + (m.createdAt ? (ageMonths(m.createdAt) < 6 ? 1 : ageMonths(m.createdAt) < 12 ? 0.5 : 0) : 0) + (c.permissive ? 0.3 : 0)).toFixed(2);
      if (c.class === "D") continue;
      const old = byKey.get(key);
      if (!old || c.downloads > old.downloads) byKey.set(key, c);
    }
  }
  const all = [...byKey.values()];
  for (const c of all) if (c.est_q4_gb != null && c.est_q4_gb > 10 && c.class !== "in catalog") c.class = c.class_arch + " + D";
  fs.writeFileSync(path.join(OUT, "survey.json"), JSON.stringify({ generated: NOW.toISOString(), have: [...have].sort(), candidates: all }, null, 1));

  const fmt = (c) => `| ${c.repo} | ${c.arch} | ${c.params_b ?? "?"}B | ${c.est_q4_gb ?? "?"} | ${c.tier} | ${c.class} | ${c.licence}${c.gated ? " (gated)" : ""} | ${c.created} | ${c.downloads} | ${c.likes} | ${c.note} |`;
  const head = "| repository | arch | params | est. Q4 GB | RAM tier | class | licence | created | downloads | likes | note |\n|---|---|---|---|---|---|---|---|---|---|---|";
  let md = `# Hugging Face survey (${NOW.toISOString().slice(0, 10)})\n\nGenerated by tools/hf-survey.js from the public API. ${all.length} candidates after dropping what the program already names (${have.size} repositories in src) and keeping the most downloaded repository per base model. Class A = the engine runs the architecture; B? = close to one it runs (inferred); C = new architecture or new kind of model; "+ D" = estimated Q4_K_M above about 10 GB. Size estimates are about 0.6 GB per billion parameters, NOT file sizes. Popularity is not quality; every model still needs its SHA-256, a token and logit comparison with llama.cpp and the experimental label until then.\n\n`;
  const counts = {};
  for (const c of all) counts[c.kind + " / " + c.class] = (counts[c.kind + " / " + c.class] || 0) + 1;
  md += "## Counts\n\n" + Object.entries(counts).sort().map(([k, v]) => `- ${k}: ${v}`).join("\n") + "\n\n";
  for (const kind of ["text", "vlm", "embed", "mlx", "st", "image", "asr", "tts"]) {
    const rows = all.filter((c) => c.kind === kind && c.class !== "in catalog").sort((a, b) => b.score - a.score);
    if (!rows.length) continue;
    md += `## ${kind}\n\n`;
    for (const cls of ["A", "B?", "C", "?", "A + D", "B? + D", "C + D", "? + D"]) {
      const r = rows.filter((c) => c.class === cls).slice(0, cls.endsWith("D") ? 8 : 20);
      if (!r.length) continue;
      md += `### ${kind}, class ${cls}\n\n${head}\n${r.map(fmt).join("\n")}\n\n`;
    }
  }
  fs.writeFileSync(path.join(OUT, "survey.md"), md);
  console.error(`done: ${all.length} candidates; ${OUT}`);
})();
