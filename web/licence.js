// Which model licences limit use, and the plain notice the screens show for each (owner decision, 2026-12-20: a model whose licence
// limits use stays in the catalog, but the limit is shown to the user; nothing is removed and no download is blocked).
//
// THE mapping is licenceNotices(license, id): every screen uses it, and a model advisor can use it too (in node: require this file).
//   license: the licence string exactly as a catalog or Hugging Face gives it; id: the catalog id, "" for a model added by address
//   returns { status, keys }: status "limits" (show the badge), "none" (nothing to show) or "unchecked" (not classified);
//   keys are the interface texts (lic_*) to show, in order.
// The notices are summaries of the licence texts, not legal advice. tools/licence.test.js fails when a catalog licence string has no
// entry below: read the licence before adding one, and do not guess numbers.

// ---- pure part
const LIC_BY_TEXT = {
  // no limit on use (keeping the licence and notices when sharing is not shown)
  "apache 2.0": [], "apache-2.0": [], "apache license 2.0": [], "mit": [],
  "mit (built on qwen 2.5, apache 2.0)": [], "mit (built on qwen3, apache 2.0)": [], "mit (built on qwen 2.5 math, apache 2.0)": [],
  "openmdw-1.1": [], "openmdw 1.1": [],
  // limits, catalog strings
  // BEN3 (background removal): MIT by its makers, built on DINOv3; read on the DINOv3 License of Meta, 2026-12-28
  "mit (built on dinov3, dinov3 license)": ["lic_dinov3"],
  "lfm open license v1.0 (usd 10m revenue cap)": ["lic_lfm"],
  "apache 2.0 + usage policy": ["lic_muse"],
  "gemma terms of use": ["lic_gemma"],
  // read on the page of NVIDIA, version of 2025-12-15 (sections 2, 3, 7, 9 and 10)
  "nvidia nemotron open model license": ["lic_nemotron"],
  // read on the LICENSE.md of the model, 2026-12-26 (MIT with a condition for services and very large companies)
  "mistral 5 ecosystem open-weight license": ["lic_mistral5"],
  "llama 3.2 community": ["lic_llama"], "llama 3.2 community license": ["lic_llama"],
  "llama 3.1 community": ["lic_llama"], "llama 3.1 community license": ["lic_llama"],
  "mit + llama 3.1 community": ["lic_llama"],
  "bigcode openrail-m v1": ["lic_bigcode"],
  // the voice model Supertonic 3: the BigScience OpenRAIL-M text (Attachment A, read on the LICENSE file of the model, 2026-12-23)
  "bigscience openrail-m": ["lic_bigscience"],
  "creativeml open rail++-m": ["lic_openrail_sd"],
  // the voices under Creative Commons Attribution-ShareAlike 4.0 (owner, 2026-12-30: accepted, the share-alike term is shown; deed read 2026-12-31)
  "cc by-sa 4.0": ["lic_sharealike"],
  "mit (model page) on a creativeml openrail-m base": ["lic_openrail_sd"],
  "stability ai community license": ["lic_stability"],
  "deepseek model license (use restrictions)": ["lic_deepseek"],
  "qwen community 1.0": ["lic_qwen"],
  // the Qwen Research License allows research or evaluation use only (read on the model's LICENSE file, 2026-12-22)
  "qwen research license (non-commercial)": ["lic_noncommercial"],
  "glm-5.3 (mit-style)": ["lic_glm"],
  "kimi k3 (mit-style)": ["lic_kimi"],
  // the text of the licence has not been read (such a model is not offered for download)
  "to be confirmed": null,
};
// tags Hugging Face gives for a repository added by address (general notices: these texts were not all read)
const LIC_BY_TAG = {
  "bsd-2-clause": [], "bsd-3-clause": [], "bsd 3-clause license": [], "cc0-1.0": [], "unlicense": [],
  "cc-by-sa-4.0": ["lic_sharealike"],
  "gemma": ["lic_gemma"],
  "llama2": ["lic_llama_other"], "llama3": ["lic_llama_other"], "llama3.1": ["lic_llama"], "llama3.2": ["lic_llama"],
  "llama3.3": ["lic_llama_other"], "llama4": ["lic_llama_other"],
  "openrail": ["lic_openrail_other"], "openrail++": ["lic_openrail_other"], "creativeml-openrail-m": ["lic_openrail_sd"],
  "bigcode-openrail-m": ["lic_bigcode"], "bigscience-openrail-m": ["lic_openrail_other"], "bigscience-bloom-rail-1.0": ["lic_openrail_other"],
  "deepseek": ["lic_openrail_other"],
  "lfm1.0": ["lic_lfm"],
};
// limits that the licence string alone does not say (an attached policy, a publisher's statement, the licence of the base model)
const LIC_BY_ID = [
  [/^gpt-oss/, ["lic_gptoss"]],
  [/^minicpm5/, ["lic_minicpm"]],
  [/^wan/, ["lic_wan"]],
  [/^sea-lion-v4/, ["lic_sealion", "lic_gemma"]],
  // EmbeddingGemma 2: Apache 2.0, and its card says deployments must adhere to the Gemma Prohibited Use Policy (read 2027-01-01)
  [/^embeddinggemma-2/, ["lic_gemma"]],
];

function licenceNotices(license, id) {
  const extra = LIC_BY_ID.find(([re]) => re.test(id || ""));
  if (extra) return { status: "limits", keys: extra[1].slice() };
  const s = String(license || "").trim().toLowerCase();
  if (!s) return { status: "unchecked", keys: [] };
  let keys = Object.prototype.hasOwnProperty.call(LIC_BY_TEXT, s) ? LIC_BY_TEXT[s]
    : Object.prototype.hasOwnProperty.call(LIC_BY_TAG, s) ? LIC_BY_TAG[s] : null;
  if (!keys && /^cc-by-nc/.test(s)) keys = ["lic_noncommercial"];
  else if (!keys && /^cc-by/.test(s)) keys = ["lic_attribution"];
  if (!keys) return { status: "unchecked", keys: ["lic_unchecked"] };
  return { status: keys.length ? "limits" : "none", keys: keys.slice() };
}
// ---- end of pure part

// The block under a model: a worded badge (not colour alone), the notices and, only when the catalog has one, the link to the licence.
// Returns null when there is nothing to show.
function licenceBox(license, id, url) {
  const n = licenceNotices(license, id);
  if (!n.keys.length) return null;
  return h("div", { class: "lic-box", role: "group", "aria-label": t("cat_license") },
    n.status === "limits" ? h("span", { class: "chip warn" }, t("lic_badge")) : null,
    n.keys.map((k) => h("div", { class: "hint" }, t(k))),
    n.status !== "none" ? h("div", { class: "hint lic-risk" }, t("lic_risk")) : null,
    url ? h("a", { href: safeHref(url), target: "_blank", rel: "noopener noreferrer" }, t("lic_read") + " (" + license + ")") : null);
}

// The same block for a screen that only has an id (document search, "Help us"): looked up in the model lists the page already has.
function licenceOfCatalog(id, mlx) {
  const list = mlx ? (typeof MLX !== "undefined" && MLX && MLX.entries) : typeof CATALOG !== "undefined" && CATALOG;
  const e = list ? list.find((x) => x.id === id) : null;
  return e ? licenceBox(e.license, e.id, e.license_url) : null;
}

if (typeof module !== "undefined" && module.exports) module.exports = { licenceNotices };
