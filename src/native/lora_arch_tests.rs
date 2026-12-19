//! A25-LORAARCH: the LoRA trainer and the adapter export for more dense architectures (Llama 3.x with RoPE factors, Mistral v0.3, Gemma 3,
//! Phi-3 / Phi-4-mini with fused matrices, Granite 4.2 dense, SmolLM3). Child module of `lora_train` (it reaches the private pieces of the
//! trainer). No model file is needed: every model here is synthetic and tiny.
//!
//! What is proven, per architecture:
//! (a) the analytic gradient of one layer, and of the whole masked loss of a two-layer model, equals central finite differences for EVERY
//!     LoRA matrix (the layer features of the architecture are all switched on: the Gemma scales, GeGLU, post norms, local RoPE table and
//!     sliding window; the Phi-3 fused pairs, partial RoPE, RoPE factors and mscale; the Granite scales; the SmolLM3 layers without RoPE);
//! (b) export then load: the GGUF adapter read back by `lora.rs` (which cuts a fused pair for the engine) re-fuses to the very same bits,
//!     the engine's branch equals the trainer's branch part by part, and the trainer on the loaded adapter gives the same loss and logits bits;
//! (c) the PEFT file has the keys the Hugging Face modeling code gives (the expected names below are written by hand from `modeling_*.py`,
//!     not taken from the exporter) and the values of the adapter;
//! (d) the architectures the trainer does not cover are refused;
//! (e) the REAL engine (`Model` + `attach_lora`) on a synthetic GGUF of the architecture agrees with the trainer's float forward without
//!     and with the exported adapter (this also checks that `real_cfg` derives the configuration the engine uses).
//!
//! Planted bugs, `BURITI_PLANT_A25_LORAARCH=<n>` (read by the tests below and, for 112, by `lora.rs`): 101 the attention scale is missing in
//! the backward (Gemma, Granite), 102 the GQA group size is wrong in the backward, 103 the fused split is swapped (k and v, gate and up),
//! 104 the sliding window is ignored in the backward, 105 the RoPE factors are ignored in the backward (Llama 3, Gemma, Phi), 106 the GELU
//! derivative loses its inner term, 107 the post norms are skipped in the backward, 108 the residual scale is missing in the backward, 109
//! the logit scale is missing in the gradient, 110 the GGUF `lora_a` is written transposed, 111 the PEFT `lora_A` is written transposed, 112
//! the loader cuts the fused k and v parts the wrong way round (only by environment variable: the loader reads it), and the existing 19, 21
//! and 22 (B untransposed in the GGUF, layer number off by one, B untransposed in PEFT). Every one of 101..111, 19, 21, 22 is caught by at
//! least one test (the test `a25_loraarch_planted_bugs_are_caught` plants them in process); 112 is caught by the export round trip when
//! the executable is started with the variable set.
//!
//! NOT covered: no real file of these architectures was trained or run; the quality of an adapter is not measured; the chat templates of
//! Gemma 3, Phi-3, Granite 4.2, SmolLM3 and Mistral were written from their documentation, not run against llama.cpp.

use super::*;
use crate::native::model::lora_tests as lt;
use std::collections::BTreeSet;

fn plant_a25() -> u32 {
    std::env::var("BURITI_PLANT_A25_LORAARCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

// ---------------------------------------------------------------------------------------------------------------------
// Tiny configurations (d = 16, hd = 8) with the features of each architecture
// ---------------------------------------------------------------------------------------------------------------------

fn base_cfg(nh: usize, nkv: usize, qk_norm: bool, rope_norm: bool, x: ArchX) -> Cfg {
    Cfg { d: 16, nh, nkv, hd: 8, ff: 24, eps: 1e-5, theta: 100.0, rope_norm, qk_norm, bias: false, x }
}

/// Inverse frequencies `theta^(-2i/n) / factor_i` (what the engine builds from `rope_freqs.weight` and the Phi short factors).
fn inv_with(theta: f32, n: usize, factors: &[f32]) -> Vec<f32> {
    (0..n / 2).map(|i| theta.powf(-(2.0 * i as f32) / n as f32) / factors[i]).collect()
}

/// (name, config, (sliding window active, local table, no RoPE) of the layer under test)
fn x_cases() -> Vec<(&'static str, Cfg, (bool, bool, bool))> {
    // Llama 3.x: adjacent-pair RoPE with `rope_freqs.weight` factors, GQA 2:1 (also what Mistral v0.3 stores, without the factors)
    let llama3 = base_cfg(2, 1, false, true, ArchX { rope_inv: inv_with(100.0, 8, &[1.0, 3.0, 6.0, 1.0]), ..ArchX::default() });
    // Gemma 3: embedding scale, GeGLU, own attention scale, post norms, QK norm, local layers (window 3, own RoPE table), linear RoPE scaling
    let gemma = base_cfg(
        4,
        2,
        true,
        false,
        ArchX {
            embed_scale: 4.0,
            gelu: true,
            att_scale: 0.31,
            window: 3,
            swa_pattern: 2,
            rope_inv: inv_with(1000.0, 8, &[2.0, 2.0, 2.0, 2.0]),
            rope_inv_local: inv_with(100.0, 8, &[1.0, 1.0, 1.0, 1.0]),
            post_norms: true,
            ..ArchX::default()
        },
    );
    // Phi-3 / Phi-4-mini: fused qkv and gate_up pairs, partial RoPE (4 of 8 dimensions), short factors, mscale, window on every layer
    let phi3 = base_cfg(
        2,
        1,
        false,
        false,
        ArchX { n_rot: 4, rope_inv: inv_with(100.0, 4, &[1.0, 4.0]), rope_mscale: 1.1, window: 3, swa_all: true, fused_qkv: true, fused_gate_up: true, ..ArchX::default() },
    );
    // Granite 4.2 dense: attention scale, residual scale (the embedding and logit scales are in the model-level test)
    let granite = base_cfg(2, 1, false, true, ArchX { att_scale: 0.45, residual_scale: 0.22, embed_scale: 2.5, logit_scale: 3.0, ..ArchX::default() });
    // SmolLM3: adjacent-pair RoPE, every 4th layer without RoPE
    let smol = base_cfg(2, 1, false, true, ArchX { nope_every: 4, ..ArchX::default() });
    vec![
        ("llama3-rope-factors", llama3, (false, false, false)),
        ("gemma3-local-layer", gemma.clone(), (true, true, false)),
        ("gemma3-global-layer", gemma, (false, false, false)),
        ("phi3-fused", phi3, (true, false, false)),
        ("granite", granite, (false, false, false)),
        ("smollm3-rope-layer", smol.clone(), (false, false, false)),
        ("smollm3-nope-layer", smol, (false, false, true)),
    ]
}

// ---------------------------------------------------------------------------------------------------------------------
// (a) Gradients: one layer, then the whole masked loss of a two-layer model
// ---------------------------------------------------------------------------------------------------------------------

/// P0's `gradcheck` for a configuration with the architecture features and empty slots (fused matrices). `plant` 101..108 reach `layer_bwd`;
/// 105 gives the backward a RoPE table without the factors.
fn gradcheck_x(c: &Cfg, flags: (bool, bool, bool), plant: u32) -> Result<(f64, String), String> {
    let cx = Cx { par: false };
    let mut s = synth(c, 5, 2, 0x5eed_a250_0001);
    s.w.swa = flags.0;
    s.w.local = flags.1;
    s.w.nope = flags.2;
    let (_, tape) = layer_fwd(cx, &s.c, &s.w, Some(&s.lo), s.scale, &s.x0, s.t, &s.cs);
    let bwd_cs = if plant == 105 {
        let mut c2 = s.c.clone();
        c2.x.rope_inv = Vec::new();
        c2.x.rope_inv_local = Vec::new();
        rope_table(&c2, s.t)
    } else {
        s.cs.clone()
    };
    let mut gr = s.lo.zeros_like();
    let dx = layer_bwd(cx, &s.c, &s.w, Some(&s.lo), s.scale, &tape, &s.dy, s.t, &bwd_cs, &mut gr, plant);
    let mut worst = 0f64;
    let mut text = String::new();
    let mut check = |name: String, analytic: &[f32], numeric: Vec<f64>| -> Result<(), String> {
        let (e, nrm) = rel(analytic, &numeric);
        if !(nrm > 1e-4) {
            return Err(format!("{name}: gradient norm {nrm:e} is too small, the check would be vacuous"));
        }
        text.push_str(&format!("  {name}: rel err {e:.2e} (norm {nrm:.3})\n"));
        worst = if worst.is_nan() || e.is_nan() { f64::NAN } else { worst.max(e) };
        Ok(())
    };
    let n = s.x0.len();
    let num = fd(&mut s, n, |s| &mut s.x0);
    check("dX".into(), &dx, num)?;
    for i in 0..7 {
        if !c.has_slot(i) {
            if s.lo.m[i].is_some() || gr.g[i].is_some() {
                return Err(format!("slot {} should be empty for this architecture", MAT_NAMES[i]));
            }
            continue;
        }
        let la = s.lo.m[i].as_ref().ok_or("a slot has no adapter")?.a.len();
        let lb = s.lo.m[i].as_ref().ok_or("a slot has no adapter")?.bt.len();
        let num = fd(&mut s, la, |s| &mut s.lo.m[i].as_mut().unwrap().a);
        check(format!("dA[{}]", MAT_NAMES[i]), &gr.g[i].as_ref().ok_or("no gradient")?.da, num)?;
        let num = fd(&mut s, lb, |s| &mut s.lo.m[i].as_mut().unwrap().bt);
        check(format!("dB[{}]", MAT_NAMES[i]), &gr.g[i].as_ref().ok_or("no gradient")?.dbt, num)?;
    }
    Ok((worst, text))
}

fn chk_layer_grad(plant: u32) -> Result<String, String> {
    let mut out = String::new();
    for (name, c, flags) in x_cases() {
        let (worst, text) = gradcheck_x(&c, flags, plant).map_err(|e| format!("{name}: {e}"))?;
        if !(worst <= GRAD_TOL) {
            return Err(format!("{name}: worst relative error {worst:e} above {GRAD_TOL:e}\n{text}"));
        }
        out.push_str(&format!("  {name}: worst rel err {worst:.2e}\n"));
    }
    Ok(out)
}

/// Model-level shapes: the same configurations, two layers whose flags follow the architecture's rule (`Cfg::layer_flags`).
fn model_cases() -> Vec<(&'static str, Cfg)> {
    let mut smol = x_cases().into_iter().find(|c| c.0 == "smollm3-nope-layer").expect("case").1;
    smol.x.nope_every = 2; // layer 1 has no RoPE, layer 0 has
    let pick = |n: &str| x_cases().into_iter().find(|c| c.0 == n).expect("case").1;
    vec![("llama3", pick("llama3-rope-factors")), ("gemma3", pick("gemma3-local-layer")), ("phi3", pick("phi3-fused")), ("granite", pick("granite")), ("smollm3", smol)]
}

fn pvt<'m>(m: &'m mut TModel<'static>, li: usize, mi: usize, which: usize) -> &'m mut Vec<f32> {
    let l = m.lora[li].m[mi].as_mut().expect("adapted matrix");
    if which == 0 {
        &mut l.a
    } else {
        &mut l.bt
    }
}

/// Finite differences of the masked loss against the analytic gradients of the whole trainer step (`tstep`: embedding scale, layers, output
/// norm, logit scale, masked head), every LoRA matrix of both layers. Plant 109 reaches `tstep`.
fn chk_model_grad(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let hc = head_cfg_model();
    let mut text = String::new();
    for (name, c) in model_cases() {
        let plan = model_plan(0)?;
        let mut m = tmodel_from_tiny(tiny_model(&c, 2, 40, 2, 0xA25_5EED));
        for li in 0..2 {
            let (swa, local, nope) = c.layer_flags(li);
            m.layers[li].swa = swa;
            m.layers[li].local = local;
            m.layers[li].nope = nope;
        }
        let out = tstep(cx, &m, &TOK, &plan, false, false, true, &hc, plant);
        let eps = 4e-2f32;
        let mut worst = 0f64;
        for li in 0..2 {
            for mi in 0..7 {
                if !c.has_slot(mi) {
                    continue;
                }
                for which in 0..2 {
                    let len = pvt(&mut m, li, mi, which).len();
                    let mut num = Vec::with_capacity(len);
                    for j in 0..len {
                        let old = pvt(&mut m, li, mi, which)[j];
                        let (up, dn) = (old + eps, old - eps);
                        pvt(&mut m, li, mi, which)[j] = up;
                        let lp = tstep(cx, &m, &TOK, &plan, false, false, false, &hc, plant).loss;
                        pvt(&mut m, li, mi, which)[j] = dn;
                        let lm = tstep(cx, &m, &TOK, &plan, false, false, false, &hc, plant).loss;
                        pvt(&mut m, li, mi, which)[j] = old;
                        num.push((lp - lm) / (up as f64 - dn as f64));
                    }
                    let g = out.grads[li].g[mi].as_ref().ok_or("no gradient")?;
                    let (e, nrm) = rel(if which == 0 { &g.da } else { &g.dbt }, &num);
                    let nm = format!("{name} layer {li} {} {}", MAT_NAMES[mi], if which == 0 { "A" } else { "B" });
                    if !(nrm > 1e-6) {
                        return Err(format!("{nm}: gradient norm {nrm:e} is too small, the check would be vacuous"));
                    }
                    worst = if worst.is_nan() || e.is_nan() { f64::NAN } else { worst.max(e) };
                    if !(e <= 4e-2) {
                        return Err(format!("{nm}: relative error {e:e} (norm {nrm:.3e}), tolerance 4e-2"));
                    }
                }
            }
        }
        text.push_str(&format!("  {name}: worst relative error {worst:.2e}, loss {:.4}\n", out.loss));
    }
    Ok(text)
}

// ---------------------------------------------------------------------------------------------------------------------
// (b), (c) Export, load, PEFT keys
// ---------------------------------------------------------------------------------------------------------------------

/// The PEFT keys (without `.lora_A.weight` / `.lora_B.weight`) and module short names the Hugging Face modeling code gives, written by hand:
/// Llama / Mistral / Granite / SmolLM3 / Gemma 3 (causal LM) `model.layers.N.self_attn.{q,k,v,o}_proj`, `model.layers.N.mlp.{gate,up,down}_proj`;
/// Gemma 3 conditional generation `model.language_model.layers.N...`; Phi-3 `self_attn.qkv_proj`, `self_attn.o_proj`, `mlp.gate_up_proj`, `mlp.down_proj`.
fn peft_expected(arch: &str, d: usize, n_layer: usize) -> (BTreeSet<String>, BTreeSet<String>) {
    let prefix = if arch == "gemma3" && d != 1152 { "base_model.model.model.language_model.layers" } else { "base_model.model.model.layers" };
    let mods: Vec<&str> = if arch == "phi3" {
        vec!["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]
    } else {
        vec!["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    };
    let mut keys = BTreeSet::new();
    for li in 0..n_layer {
        for m in &mods {
            keys.insert(format!("{prefix}.{li}.{m}.lora_A.weight"));
            keys.insert(format!("{prefix}.{li}.{m}.lora_B.weight"));
        }
    }
    let shorts = mods.iter().map(|m| m.rsplit('.').next().unwrap().to_string()).collect();
    (keys, shorts)
}

fn export_cases() -> Vec<(&'static str, &'static str, Cfg)> {
    let pick = |n: &str| x_cases().into_iter().find(|c| c.0 == n).expect("case").1;
    vec![("llama", "llama", pick("llama3-rope-factors")), ("gemma3", "gemma3", pick("gemma3-local-layer")), ("phi3", "phi3", pick("phi3-fused")), ("granite", "granite", pick("granite")), ("smollm3", "smollm3", pick("smollm3-nope-layer"))]
}

/// Export, load, re-fuse, compare, PEFT. Planted: 19, 21, 22, 110, 111 (and 112 by environment variable).
fn chk_roundtrip(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let hc = head_cfg_model();
    let mut text = String::new();
    for (name, arch, c) in export_cases() {
        let n_layer = 2usize;
        let mut m = tmodel_from_tiny(tiny_model(&c, n_layer, 40, 2, 0xA25_00C1));
        let alpha = m.scale * 2.0; // rank 2
        let lay = ExportLayout::of(&c, arch);
        let dir = lt::Files::new("a25export");
        let (base, ad) = (dir.path("base.gguf"), dir.path("ad.gguf"));
        write_min_base(&base, arch, &c, n_layer)?;
        export_adapter_gguf_with(&ad, &lay, alpha, &m.lora, ExpType::F32, plant)?;
        let g = Gguf::open(&base)?;
        let info = lora_io::inspect_against(&ad, &g, true).map_err(|e| format!("{name}: {e}"))?;
        let slots = (0..7).filter(|&i| c.has_slot(i)).count();
        if info.tensors != n_layer * slots || info.layers != n_layer || info.rank_min != 2 || info.rank_max != 2 || info.arch != arch || info.alpha != alpha {
            return Err(format!("{name}: the loader reads {} matrices (expected {}), {} layers, rank {}..{}, arch {}, alpha {}", info.tensors, n_layer * slots, info.layers, info.rank_min, info.rank_max, info.arch, info.alpha));
        }
        let adp = lora_io::load(&ad, &g, 1.0).map_err(|e| format!("{name}: {e}"))?;
        let (back, sc) = lora_from_adapter(&adp, &c, n_layer).map_err(|e| format!("{name}: {e}"))?;
        if sc.to_bits() != m.scale.to_bits() {
            return Err(format!("{name}: the loader's scale is {sc}, the trainer's is {}", m.scale));
        }
        for li in 0..n_layer {
            for mi in 0..7 {
                match (&m.lora[li].m[mi], &back[li].m[mi]) {
                    (None, None) => {}
                    (Some(x), Some(y)) => {
                        if !bits_equal(&x.a, &y.a) || !bits_equal(&x.bt, &y.bt) {
                            return Err(format!("{name}: layer {li} {}: the loaded (and re-fused) numbers differ from the exported ones", MAT_NAMES[mi]));
                        }
                    }
                    _ => return Err(format!("{name}: layer {li} {}: a slot is present on one side only", MAT_NAMES[mi])),
                }
            }
        }
        // the engine's branch (what the loader cut for the engine) against the trainer's branch of the whole fused pair, part by part
        let mut rng = Rng(0xFEED | 1);
        let mut worst = 0f64;
        for li in 0..n_layer {
            for mi in 0..7 {
                let Some(l) = m.lora[li].m[mi].as_ref() else { continue };
                let x: Vec<f32> = (0..3 * l.inn).map(|_| rng.f()).collect();
                let mut y_t = vec![0f32; 3 * l.out];
                lora_fwd(cx, l, m.scale, &x, 3, &mut y_t);
                let parts: Vec<(usize, usize, usize)> = match mi {
                    M_Q if c.x.fused_qkv => vec![(M_Q, 0, c.qd()), (M_K, c.qd(), c.kvd()), (M_V, c.qd() + c.kvd(), c.kvd())],
                    M_G if c.x.fused_gate_up => vec![(M_G, 0, c.ff), (M_U, c.ff, c.ff)],
                    _ => vec![(mi, 0, l.out)],
                };
                for (pi, r0, n) in parts {
                    let mut y_e = vec![0f32; 3 * n];
                    adp.mat(li, pi).ok_or_else(|| format!("{name}: the loader lost the part {}", MAT_NAMES[pi]))?.apply(&x, 3, &mut y_e);
                    let want: Vec<f32> = (0..3).flat_map(|ti| y_t[ti * l.out + r0..ti * l.out + r0 + n].to_vec()).collect();
                    let e = max_rel_vec(&y_e, &want);
                    worst = worst.max(e);
                    if !(e <= 1e-5) {
                        return Err(format!("{name}: layer {li} {}: the engine's LoRA branch differs from the trainer's (rel {e:e})", MAT_NAMES[pi]));
                    }
                }
            }
        }
        // the trainer on the loaded adapter: the same bits
        let plan = model_plan(0)?;
        let l0 = tstep(cx, &m, &TOK, &plan, false, true, false, &hc, 0).loss;
        let lg0 = forward_logits(cx, &m, &TOK);
        let orig = std::mem::replace(&mut m.lora, back);
        let l1 = tstep(cx, &m, &TOK, &plan, false, true, false, &hc, 0).loss;
        let lg1 = forward_logits(cx, &m, &TOK);
        m.lora = orig;
        if l0.to_bits() != l1.to_bits() || lg0.iter().zip(&lg1).any(|(a, b)| !bits_equal(a, b)) {
            return Err(format!("{name}: export then load gave other loss or logits bits"));
        }
        // PEFT: the keys of the Hugging Face modeling code, the shapes, the values
        let pdir = dir.path("peft");
        export_peft_with(&pdir, "synthetic-base", &lay, alpha, &m.lora, plant)?;
        let st = parse_safetensors(&std::fs::read(pdir.join("adapter_model.safetensors")).map_err(|e| e.to_string())?)?;
        let (want_keys, want_mods) = peft_expected(arch, c.d, n_layer);
        let got_keys: BTreeSet<String> = st.keys().cloned().collect();
        if got_keys != want_keys {
            let extra: Vec<&String> = got_keys.difference(&want_keys).take(3).collect();
            let missing: Vec<&String> = want_keys.difference(&got_keys).take(3).collect();
            return Err(format!("{name}: the PEFT keys differ from the Hugging Face names (unexpected {extra:?}, missing {missing:?})"));
        }
        for li in 0..n_layer {
            for mi in 0..7 {
                let Some(l) = m.lora[li].m[mi].as_ref() else { continue };
                let kind = lay.peft_kind(mi);
                let prefix = if arch == "gemma3" && c.d != 1152 { "base_model.model.model.language_model.layers" } else { "base_model.model.model.layers" };
                let key = format!("{prefix}.{li}.{kind}");
                let (sa, va) = st.get(&format!("{key}.lora_A.weight")).ok_or_else(|| format!("{name}: missing {key}.lora_A.weight"))?;
                let (sb, vb) = st.get(&format!("{key}.lora_B.weight")).ok_or_else(|| format!("{name}: missing {key}.lora_B.weight"))?;
                if sa != &vec![l.r, l.inn] || sb != &vec![l.out, l.r] {
                    return Err(format!("{name}: {key}: wrong shapes {sa:?} {sb:?}"));
                }
                if !bits_equal(va, &l.a) || !bits_equal(vb, &transpose_bt(l)) {
                    return Err(format!("{name}: {key}: the PEFT values differ from the adapter"));
                }
            }
        }
        let cfgj: serde_json::Value = serde_json::from_slice(&std::fs::read(pdir.join("adapter_config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let got_mods: BTreeSet<String> = cfgj["target_modules"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
        if cfgj["r"].as_u64() != Some(2) || cfgj["peft_type"] != "LORA" || got_mods != want_mods {
            return Err(format!("{name}: the PEFT configuration is wrong: {cfgj}"));
        }
        text.push_str(&format!("  {name}: {} matrices per layer, engine branch vs trainer worst rel {worst:.1e}, logits bit-equal after export and load, {} PEFT keys\n", slots, st.len()));
    }
    Ok(text)
}

// ---------------------------------------------------------------------------------------------------------------------
// (d) Refusals
// ---------------------------------------------------------------------------------------------------------------------

fn chk_refusals(_plant: u32) -> Result<String, String> {
    let c = x_cases().into_iter().find(|c| c.0 == "granite").expect("case").1;
    let m = tmodel_from_tiny(tiny_model(&c, 1, 40, 2, 0xA25_0DE));
    let dir = lt::Files::new("a25refuse");
    // the export refuses the architectures the trainer does not cover (MoE, hybrid, multimodal, other)
    for arch in ["qwen35", "qwen3moe", "gpt-oss", "lfm2", "lfm3", "gemma4", "deepseek2", "granitemoe", "mistral3", "qwen3next", "olmoe"] {
        if export_adapter_gguf_with(&dir.path("x.gguf"), &ExportLayout::for_arch(arch), 4.0, &m.lora, ExpType::F32, 0).is_ok() {
            return Err(format!("an adapter for {arch} was exported"));
        }
    }
    // an adapter with a pair on k (a slot that Phi-3 fuses into q) is not exported with the Phi-3 layout
    let mut fused = ExportLayout::for_arch("phi3");
    fused.fused_qkv = true;
    if export_adapter_gguf_with(&dir.path("y.gguf"), &fused, 4.0, &m.lora, ExpType::F32, 0).is_ok() || export_peft_with(&dir.path("py"), "b", &fused, 4.0, &m.lora, 0).is_ok() {
        return Err("a pair on a part of a fused matrix was exported".to_string());
    }
    // `real_cfg` refuses a model of another architecture; `product::supports` refuses by the architecture and by experts
    let mut kv = Kv::new();
    kv.str("general.architecture", "qwen3moe");
    let ts = vec![OutTensor { name: "token_embd.weight".to_string(), dims: vec![4, 4], ty: 0, data: vec![0u8; 64] }];
    let p = dir.path("moe.gguf");
    write_atomic(&p, &gguf_file_bytes(&kv, &ts))?;
    if product::supports(&p) != Err("lora_why_arch") {
        return Err("a qwen3moe file was not refused by supports()".to_string());
    }
    let g = Gguf::open(&p)?;
    if real_cfg(&g).is_ok() {
        return Err("real_cfg accepted a qwen3moe file".to_string());
    }
    // a covered architecture with expert tensors is refused as well
    let mut kv = Kv::new();
    kv.str("general.architecture", "qwen3");
    let mut ts = vec![OutTensor { name: "blk.0.attn_q.weight".to_string(), dims: vec![4, 4], ty: 0, data: vec![0u8; 64] }];
    ts.push(OutTensor { name: "blk.0.ffn_gate.weight".to_string(), dims: vec![4, 4], ty: 0, data: vec![0u8; 64] });
    ts.push(OutTensor { name: "blk.0.ffn_gate_exps.weight".to_string(), dims: vec![4, 4, 2], ty: 0, data: vec![0u8; 128] });
    let p2 = dir.path("moe2.gguf");
    write_atomic(&p2, &gguf_file_bytes(&kv, &ts))?;
    if product::supports(&p2) != Err("lora_why_arch") {
        return Err("a dense-looking file with expert tensors was not refused".to_string());
    }
    // the covered list
    for a in ["llama", "qwen2", "qwen3", "gemma3", "phi3", "granite", "smollm3"] {
        if !product::SUPPORTED.contains(&a) {
            return Err(format!("{a} is missing from the covered architectures"));
        }
    }
    Ok("MoE, hybrid, multimodal and unknown architectures refused; a pair on a fused part refused".to_string())
}

// ---------------------------------------------------------------------------------------------------------------------
// (e) The real engine on a synthetic GGUF of each architecture
// ---------------------------------------------------------------------------------------------------------------------

fn kv_bool(kv: &mut Kv, k: &str, v: bool) {
    kv.key(k, 7);
    kv.buf.push(v as u8);
}

fn kv_arr(kv: &mut Kv, k: &str, ty: u32, n: usize) {
    kv.key(k, 9);
    kv.buf.extend_from_slice(&ty.to_le_bytes());
    kv.buf.extend_from_slice(&(n as u64).to_le_bytes());
}

fn kv_strs(kv: &mut Kv, k: &str, v: &[String]) {
    kv_arr(kv, k, 8, v.len());
    for s in v {
        kv.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        kv.buf.extend_from_slice(s.as_bytes());
    }
}

fn kv_i32s(kv: &mut Kv, k: &str, v: &[i32]) {
    kv_arr(kv, k, 5, v.len());
    v.iter().for_each(|x| kv.buf.extend_from_slice(&x.to_le_bytes()));
}

fn kv_f32s(kv: &mut Kv, k: &str, v: &[f32]) {
    kv_arr(kv, k, 6, v.len());
    v.iter().for_each(|x| kv.buf.extend_from_slice(&x.to_le_bytes()));
}

/// An F32 tensor of a test file: `dims` with the columns first, as GGUF stores them.
fn ot(name: &str, dims: Vec<usize>, vals: Vec<f32>) -> OutTensor {
    OutTensor { name: name.to_string(), dims: dims.iter().map(|&d| d as u64).collect(), ty: 0, data: vals.iter().flat_map(|v| v.to_le_bytes()).collect() }
}

fn mat_t(name: &str, rows: usize, cols: usize, rng: &mut Rng) -> OutTensor {
    let k = 1.5 / (cols as f32).sqrt() * 1.7;
    ot(name, vec![cols, rows], (0..rows * cols).map(|_| rng.f() * k).collect())
}

fn norm_t(name: &str, n: usize, rng: &mut Rng) -> OutTensor {
    ot(name, vec![n], (0..n).map(|_| 1.0 + rng.f() * 0.3).collect())
}

/// A byte-level BPE vocabulary with the given control tokens (the first is the BOS, the last the EOS), as `lora_tests::bpe_vocab` writes.
fn bpe_vocab_x(kv: &mut Kv, pre: &str, ctrl: &[&str]) -> usize {
    let mut tokens = Vec::new();
    let mut extra = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap() } else { extra += 1; char::from_u32(255 + extra).unwrap() }.to_string());
    }
    let mut types = vec![1i32; 256];
    for c in ctrl {
        tokens.push(c.to_string());
        types.push(3);
    }
    let n = tokens.len();
    kv.str("tokenizer.ggml.model", "gpt2");
    kv.str("tokenizer.ggml.pre", pre);
    kv_strs(kv, "tokenizer.ggml.tokens", &tokens);
    kv_strs(kv, "tokenizer.ggml.merges", &["z z".to_string()]);
    kv_i32s(kv, "tokenizer.ggml.token_type", &types);
    kv.u32("tokenizer.ggml.bos_token_id", 256);
    kv.u32("tokenizer.ggml.eos_token_id", (n - 1) as u32);
    kv_bool(kv, "tokenizer.ggml.add_bos_token", false);
    n
}

/// A SentencePiece vocabulary (specials, 256 byte tokens, letters, the given control tokens, the word-start mark), the shape of the Gemma
/// fixture; the BOS is id 2 and the EOS id 1.
fn spm_vocab_x(kv: &mut Kv, extra: &[&str]) -> usize {
    let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>"].map(String::from).to_vec();
    let mut types = vec![3i32; 4];
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    for c in 'a'..='z' {
        tokens.push(c.to_string());
        types.push(1);
    }
    for s in extra {
        tokens.push(s.to_string());
        types.push(3);
    }
    tokens.push("\u{2581}".to_string());
    types.push(1);
    let n = tokens.len();
    kv.str("tokenizer.ggml.model", "llama");
    kv_strs(kv, "tokenizer.ggml.tokens", &tokens);
    kv_f32s(kv, "tokenizer.ggml.scores", &vec![0.0; n]);
    kv_i32s(kv, "tokenizer.ggml.token_type", &types);
    kv.u32("tokenizer.ggml.bos_token_id", 2);
    kv.u32("tokenizer.ggml.eos_token_id", 1);
    kv_bool(kv, "tokenizer.ggml.add_bos_token", true);
    kv_bool(kv, "tokenizer.ggml.add_space_prefix", false);
    n
}

/// A synthetic GGUF of `arch` (4 heads of 16, 2 key/value heads, width 64, feed-forward 96) with random F32 weights and the metadata and
/// tensors the engine's loader reads for that architecture.
fn write_arch_base(arch: &str, n_layer: usize, path: &std::path::Path) -> Result<(), String> {
    let (e, h, kvh, hd, ff) = (lt::E, lt::H, lt::KVH, lt::HD, lt::FF);
    let (qd, kvd) = (h * hd, kvh * hd);
    let mut rng = Rng((0xA25_0000u64 + arch.len() as u64) | 1);
    let mut w = Kv::new();
    w.str("general.architecture", arch);
    let k = |x: &str| format!("{arch}.{x}");
    w.u32(&k("block_count"), n_layer as u32);
    w.u32(&k("context_length"), 512);
    w.u32(&k("embedding_length"), e as u32);
    w.u32(&k("feed_forward_length"), ff as u32);
    w.u32(&k("attention.head_count"), h as u32);
    w.u32(&k("attention.head_count_kv"), kvh as u32);
    w.u32(&k("attention.key_length"), hd as u32);
    w.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    w.f32(&k("rope.freq_base"), 10000.0);
    let mut extra: Vec<OutTensor> = Vec::new();
    let vocab = match arch {
        "gemma3" => {
            w.u32(&k("attention.sliding_window"), 5);
            w.u32(&k("attention.sliding_window_pattern"), 2);
            w.f32(&k("rope.freq_base_swa"), 100.0);
            w.str(&k("rope.scaling.type"), "linear");
            w.f32(&k("rope.scaling.factor"), 2.0);
            spm_vocab_x(&mut w, &["<start_of_turn>", "<end_of_turn>"])
        }
        "phi3" => {
            w.u32(&k("attention.sliding_window"), 6);
            w.u32(&k("rope.dimension_count"), (hd / 2) as u32);
            w.f32(&k("rope.scaling.attn_factor"), 1.07);
            extra.push(ot("rope_factors_short.weight", vec![hd / 4], vec![1.0, 1.6, 2.2, 1.3]));
            spm_vocab_x(&mut w, &["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"])
        }
        "granite" => {
            w.f32(&k("embedding_scale"), 2.0);
            w.f32(&k("attention.scale"), 0.1);
            w.f32(&k("residual_scale"), 0.4);
            w.f32(&k("logit_scale"), 4.0);
            w.str("tokenizer.chat_template", "<|im_start|> truncate_history_thinking");
            bpe_vocab_x(&mut w, "granite-docling", &["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
        }
        _ => {
            // smollm3
            w.str("tokenizer.chat_template", "<|im_start|> Reasoning Mode");
            bpe_vocab_x(&mut w, "smaug-bpe", &["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
        }
    };
    let mut ts: Vec<OutTensor> = Vec::new();
    ts.push(mat_t("token_embd.weight", vocab, e, &mut rng));
    ts.push(norm_t("output_norm.weight", e, &mut rng));
    for i in 0..n_layer {
        let p = |x: &str| format!("blk.{i}.{x}.weight");
        ts.push(norm_t(&p("attn_norm"), e, &mut rng));
        if arch == "phi3" {
            ts.push(mat_t(&p("attn_qkv"), qd + 2 * kvd, e, &mut rng));
        } else {
            ts.push(mat_t(&p("attn_q"), qd, e, &mut rng));
            ts.push(mat_t(&p("attn_k"), kvd, e, &mut rng));
            ts.push(mat_t(&p("attn_v"), kvd, e, &mut rng));
        }
        ts.push(mat_t(&p("attn_output"), e, qd, &mut rng));
        if arch == "gemma3" {
            ts.push(norm_t(&p("attn_q_norm"), hd, &mut rng));
            ts.push(norm_t(&p("attn_k_norm"), hd, &mut rng));
            ts.push(norm_t(&p("post_attention_norm"), e, &mut rng));
            ts.push(norm_t(&p("post_ffw_norm"), e, &mut rng));
        }
        ts.push(norm_t(&p("ffn_norm"), e, &mut rng));
        if arch == "phi3" {
            ts.push(mat_t(&p("ffn_up"), 2 * ff, e, &mut rng));
        } else {
            ts.push(mat_t(&p("ffn_gate"), ff, e, &mut rng));
            ts.push(mat_t(&p("ffn_up"), ff, e, &mut rng));
        }
        ts.push(mat_t(&p("ffn_down"), e, ff, &mut rng));
    }
    ts.extend(extra);
    write_atomic(path, &gguf_file_bytes(&w, &ts))
}

fn max_abs_logits(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

fn engine_logits(path: &std::path::Path, adapter: Option<&std::path::Path>, toks: &[u32]) -> Result<Vec<Vec<f32>>, String> {
    let mut me = crate::native::model::Model::load_with(path, false)?;
    if let Some(a) = adapter {
        let skipped = me.attach_lora(&[(a.to_path_buf(), 1.0)]);
        if !skipped.is_empty() {
            return Err(format!("the engine refused the exported adapter: {skipped:?}"));
        }
    }
    let mut s = me.new_session(128);
    let mut out = Vec::with_capacity(toks.len());
    for (i, &t) in toks.iter().enumerate() {
        me.forward(&mut s, t, i, true);
        out.push(s.logits.clone());
    }
    Ok(out)
}

/// The engine and the trainer agree without and with the exported adapter on a synthetic file of `arch`. Planted: 19, 21, 110 (the export),
/// 112 (the loader's cut of the fused parts, by environment variable), 101..109 do not reach this path.
fn chk_engine_e2e(arch: &str, plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let dir = lt::Files::new("a25engine");
    let path = dir.path("base.gguf");
    // SmolLM3 needs four layers for its first layer without RoPE (the fourth)
    let n_layer = if arch == "smollm3" { 4 } else { 2 };
    write_arch_base(arch, n_layer, &path)?;
    let g = Gguf::open(&path)?;
    let mut m = tmodel_from_gguf(&g, 4, 8.0, 3).map_err(|e| format!("{arch}: the trainer's loader refused the file: {e}"))?;
    // what `real_cfg` must have derived (the rules of the engine)
    let c = m.c.clone();
    let ok = match arch {
        "gemma3" => c.x.post_norms && c.x.gelu && c.x.window == 5 && c.x.swa_pattern == 2 && !c.x.rope_inv_local.is_empty() && !c.x.rope_inv.is_empty() && (c.x.embed_scale - 8.0).abs() < 1e-6 && c.qk_norm && !c.rope_norm,
        "phi3" => c.x.fused_qkv && c.x.fused_gate_up && c.n_rot() == lt::HD / 2 && c.x.window == 6 && c.x.swa_all && (c.x.rope_mscale - 1.07).abs() < 1e-6 && c.x.rope_inv.len() == lt::HD / 4,
        "granite" => c.x.residual_scale == 0.4 && c.x.logit_scale == 4.0 && (c.x.att_scale - 0.1).abs() < 1e-7 && c.x.embed_scale == 2.0 && c.rope_norm,
        _ => c.x.nope_every == 4 && c.rope_norm && c.layer_flags(3).2 && !c.layer_flags(2).2,
    };
    if !ok {
        return Err(format!("{arch}: real_cfg derived another configuration than the engine's rules: {:?}", c.x));
    }
    let mut rng = Rng(0xE2E | 1);
    let r = 4usize;
    m.lora = (0..n_layer).map(|_| LayerLora::random(&m.c, r, &mut rng, 0.2, 0.2)).collect();
    m.scale = 8.0 / r as f32;
    let ad_path = dir.path("ad.gguf");
    export_adapter_gguf_with(&ad_path, &ExportLayout::of(&m.c, arch), 8.0, &m.lora, ExpType::F32, plant)?;
    let toks: Vec<u32> = lt::prompt().into_iter().take(24).collect();
    let mine_lora = forward_logits(cx, &m, &toks);
    let saved = m.scale;
    m.scale = 0.0;
    let mine_base = forward_logits(cx, &m, &toks);
    m.scale = saved;
    let eng_base = engine_logits(&path, None, &toks).map_err(|e| format!("{arch}: {e}"))?;
    let eng_lora = engine_logits(&path, Some(&ad_path), &toks).map_err(|e| format!("{arch}: {e}"))?;
    let scale_ref = mine_lora.iter().flat_map(|v| v.iter()).fold(0f32, |a, b| a.max(b.abs()));
    let base_err = max_abs_logits(&eng_base, &mine_base);
    let lora_err = max_abs_logits(&eng_lora, &mine_lora);
    let effect = max_abs_logits(&mine_lora, &mine_base);
    let eff_engine = max_abs_logits(&eng_lora, &eng_base);
    if !(base_err <= 0.02 * scale_ref + 1e-3) {
        return Err(format!("{arch}: WITHOUT an adapter the engine and the trainer's float forward differ by {base_err} (logit scale {scale_ref}): the trainer's layer or its configuration is not the engine's"));
    }
    if !(effect > 0.05 && effect > 5.0 * (base_err + 1e-3)) {
        return Err(format!("{arch}: the adapter has little effect ({effect}) against the base mismatch ({base_err}): the comparison would prove nothing"));
    }
    if !(lora_err <= 3.0 * base_err + 0.01 * scale_ref) {
        return Err(format!("{arch}: WITH the exported adapter the engine differs from the trainer by {lora_err} (base mismatch {base_err}, effect {effect}): the exported file is not what the trainer trained"));
    }
    if !(eff_engine > 0.5 * effect) {
        return Err(format!("{arch}: the engine barely moved with the adapter ({eff_engine} against {effect} in the trainer)"));
    }
    Ok(format!("{arch}: logit scale {scale_ref:.2}: engine vs trainer without adapter {base_err:.1e}, with the exported adapter {lora_err:.1e}; adapter effect {effect:.2} (engine {eff_engine:.2})"))
}

// ---------------------------------------------------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------------------------------------------------

fn run_chk25(f: fn(u32) -> Result<String, String>) {
    let p = plant_a25();
    match f(p) {
        Ok(s) => println!("a25 loraarch (plant {p}):\n{s}"),
        Err(e) => panic!("{e} (plant {p})"),
    }
}

/// `BURITI_PLANT_A25_LORAARCH=<101..108>` must make this fail.
#[test]
fn a25_loraarch_layer_gradients_match_finite_differences() {
    run_chk25(chk_layer_grad);
}

/// `BURITI_PLANT_A25_LORAARCH=<109>` must make this fail.
#[test]
fn a25_loraarch_model_gradients_match_finite_differences() {
    run_chk25(chk_model_grad);
}

/// `BURITI_PLANT_A25_LORAARCH=<19|21|22|110|111|112>` must make this fail.
#[test]
fn a25_loraarch_export_load_and_peft_keys() {
    run_chk25(chk_roundtrip);
}

#[test]
fn a25_loraarch_refusals() {
    run_chk25(chk_refusals);
}

#[test]
fn a25_loraarch_engine_end_to_end_gemma3() {
    let p = plant_a25();
    println!("{}", chk_engine_e2e("gemma3", p).unwrap_or_else(|e| panic!("{e} (plant {p})")));
}

#[test]
fn a25_loraarch_engine_end_to_end_phi3() {
    let p = plant_a25();
    println!("{}", chk_engine_e2e("phi3", p).unwrap_or_else(|e| panic!("{e} (plant {p})")));
}

#[test]
fn a25_loraarch_engine_end_to_end_granite() {
    let p = plant_a25();
    println!("{}", chk_engine_e2e("granite", p).unwrap_or_else(|e| panic!("{e} (plant {p})")));
}

#[test]
fn a25_loraarch_engine_end_to_end_smollm3() {
    let p = plant_a25();
    println!("{}", chk_engine_e2e("smollm3", p).unwrap_or_else(|e| panic!("{e} (plant {p})")));
}

/// Every planted bug that can be planted in process is caught by the check that is written for it, and the unplanted run passes.
#[test]
fn a25_loraarch_planted_bugs_are_caught() {
    assert!(chk_layer_grad(0).is_ok(), "baseline of the layer gradients");
    assert!(chk_model_grad(0).is_ok(), "baseline of the model gradients");
    assert!(chk_roundtrip(0).is_ok(), "baseline of the export round trip");
    for plant in 101..=108u32 {
        assert!(chk_layer_grad(plant).is_err(), "planted bug {plant} was NOT caught by the layer gradient check");
    }
    assert!(chk_model_grad(109).is_err(), "planted bug 109 was NOT caught by the model gradient check");
    for plant in [19u32, 21, 22, 110, 111] {
        assert!(chk_roundtrip(plant).is_err(), "planted bug {plant} was NOT caught by the export round trip");
    }
}
