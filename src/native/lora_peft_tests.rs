//! Tests of the PEFT adapter importer and of the LoRA of the experts and the router (D507). Two kinds: (1) loader tests on tiny GGUF
//! stand-ins that hold only the metadata and the tensor shapes (the loader reads nothing else of the base), against matrices written
//! by hand; (2) a whole MoE model (`gpu_moe_kit`, float weights): the engine with the adapter attached must give the logits of the SAME
//! model with `W + scale * B A` written into its weights (the merged reference), and the batch path must equal the token path bit for bit.
//! Plants: `BURITI_PLANT_A44_PEFT=<n>`, see `tools/plants.js` (1 expert index shifted, 2 gate and up swapped, 3 rsLoRA scale as alpha/r,
//! 4 alpha_pattern ignored, 5 no Q/K row permutation for llama, 6 fused qkv cut the wrong way, 7 router adapter dropped, 8 the batch
//! path of the MoE skips the router adapter, 9 the token path of the MoE skips the down adapter of the experts).

use super::gpu_moe_kit::{write_moe_with, Gt, MoeSpec, QkNorm};
use super::lora_tests::{assert_batches_equal_sequential, prompt, write_gguf, Files, Tn};
use super::new_arch_tests::W;
use super::Model;
use crate::errcode;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::native::lora::{self, DOWN, GATE, K, O, Q, UP, V};
use std::path::{Path, PathBuf};

fn rng(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// ------------------------------------------------------------------------------------------------------------------
// files
// ------------------------------------------------------------------------------------------------------------------

struct Pt {
    /// the name after `base_model.model.`, without the `.lora_A.weight` part
    module: String,
    rank: usize,
    inn: usize,
    out: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

fn pt(module: &str, rank: usize, inn: usize, out: usize, s: &mut u64, amp: f32) -> Pt {
    Pt { module: module.to_string(), rank, inn, out, a: (0..rank * inn).map(|_| rng(s) * amp).collect(), b: (0..out * rank).map(|_| rng(s) * amp).collect() }
}

fn cfg_json(alpha: f64, extra: &str) -> String {
    format!("{{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":{alpha},\"base_model_name_or_path\":\"x/y\"{}}}", if extra.is_empty() { String::new() } else { format!(",{extra}") })
}

/// Writes `adapter_model.safetensors` (F32) and `adapter_config.json` into `dir`; returns the path of the safetensors file.
fn write_peft(dir: &Path, cfg: &str, items: &[Pt]) -> PathBuf {
    let mut names = Vec::new();
    for it in items {
        names.push((format!("base_model.model.{}.lora_A.weight", it.module), vec![it.rank, it.inn], bytes(&it.a)));
        names.push((format!("base_model.model.{}.lora_B.weight", it.module), vec![it.out, it.rank], bytes(&it.b)));
    }
    let refs: Vec<(&str, StDtype, &[usize], &[u8])> = names.iter().map(|(n, s, b)| (n.as_str(), StDtype::F32, &s[..], &b[..])).collect();
    let p = dir.join("adapter_model.safetensors");
    write_safetensors(&p, &refs, Some("pt"));
    std::fs::write(dir.join("adapter_config.json"), cfg).unwrap();
    p
}

/// A GGUF that holds the metadata and the SHAPES of the tensors only (tiny zero data): enough for the loader, which reads no weights.
fn mini_base(path: &Path, arch: &str, n_layer: usize, kv: &[(&str, u32)], tensors: &[(&str, Vec<usize>)]) {
    let mut h = W::default();
    h.str("general.architecture", arch);
    h.u32(&format!("{arch}.block_count"), n_layer as u32);
    for (k, v) in kv {
        h.u32(&format!("{arch}.{k}"), *v);
    }
    let ts: Vec<Tn> = tensors
        .iter()
        .flat_map(|(name, dims)| (0..n_layer).map(move |l| (name.replace("{l}", &l.to_string()), dims.clone())))
        .map(|(name, dims)| Tn { name, dims: dims.clone(), ty: 0, data: vec![0u8; dims.iter().product::<usize>() * 4] })
        .collect();
    write_gguf(&h, &ts, path);
}

fn code_of(e: &str) -> String {
    errcode::parse(e).map(|(c, _, _)| c).unwrap_or_else(|| e.to_string())
}

fn err(r: Result<lora::Adapter, String>) -> String {
    code_of(&r.err().expect("expected a refusal"))
}

// ------------------------------------------------------------------------------------------------------------------
// the loader on dense stand-ins
// ------------------------------------------------------------------------------------------------------------------

const E: usize = 8;

fn dense_base(path: &Path, arch: &str, nh: usize, nkv: usize, hd: usize) {
    let (qd, kvd) = (nh * hd, nkv * hd);
    mini_base(
        path,
        arch,
        2,
        &[("attention.head_count", nh as u32), ("attention.head_count_kv", nkv as u32), ("attention.key_length", hd as u32), ("embedding_length", E as u32)],
        &[
            ("blk.{l}.attn_q.weight", vec![E, qd]),
            ("blk.{l}.attn_k.weight", vec![E, kvd]),
            ("blk.{l}.attn_v.weight", vec![E, kvd]),
            ("blk.{l}.attn_output.weight", vec![qd, E]),
            ("blk.{l}.ffn_gate.weight", vec![E, 12]),
            ("blk.{l}.ffn_up.weight", vec![E, 12]),
            ("blk.{l}.ffn_down.weight", vec![12, E]),
        ],
    );
}

fn dense_items(s: &mut u64, qd: usize, kvd: usize) -> Vec<Pt> {
    let mut v = Vec::new();
    for l in 0..2 {
        let p = |x: &str| format!("model.layers.{l}.{x}");
        v.push(pt(&p("self_attn.q_proj"), 4, E, qd, s, 0.5));
        v.push(pt(&p("self_attn.k_proj"), 4, E, kvd, s, 0.5));
        v.push(pt(&p("self_attn.v_proj"), 4, E, kvd, s, 0.5));
        v.push(pt(&p("self_attn.o_proj"), 4, qd, E, s, 0.5));
        v.push(pt(&p("mlp.gate_proj"), 4, E, 12, s, 0.5));
        v.push(pt(&p("mlp.up_proj"), 4, E, 12, s, 0.5));
        v.push(pt(&p("mlp.down_proj"), 4, 12, E, s, 0.5));
    }
    v
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn a44_peft_dense_matrices_land_in_the_right_slots_with_the_right_scale() {
    let f = Files::new("a44-dense");
    let base = f.path("b.gguf");
    dense_base(&base, "qwen2", 2, 1, 4);
    let mut s = 7;
    let items = dense_items(&mut s, 8, 4);
    let p = write_peft(&f.dir, &cfg_json(8.0, ""), &items);
    let g = lora::open_base(&base).unwrap();
    let ad = lora::load(&p, &g, 1.5).unwrap();
    let kinds = [Q, K, V, O, GATE, UP, DOWN];
    for l in 0..2 {
        for (i, kind) in kinds.iter().enumerate() {
            let it = &items[l * 7 + i];
            let m = ad.mat(l, *kind).unwrap_or_else(|| panic!("layer {l} kind {kind} missing"));
            assert!(bits_eq(&m.a, &it.a) && bits_eq(&m.b, &it.b), "layer {l} kind {kind}: A or B differ");
            assert_eq!((m.rank, m.in_dim, m.out_dim), (4, it.inn, it.out));
            // the expression of the GGUF loader: user * alpha / rank
            assert_eq!(m.scale.to_bits(), (1.5f32 * 8.0 / 4.0).to_bits());
        }
    }
    assert_eq!(ad.info.tensors, 14);
    assert!(ad.info.targets.contains(&"attn_q".to_string()));
}

#[test]
fn a44_peft_rslora_and_alpha_pattern_set_the_scale() {
    let f = Files::new("a44-scale");
    let base = f.path("b.gguf");
    dense_base(&base, "qwen2", 2, 1, 4);
    let mut s = 8;
    let items = dense_items(&mut s, 8, 4);
    let g = lora::open_base(&base).unwrap();
    let p = write_peft(&f.dir, &cfg_json(8.0, "\"use_rslora\":true"), &items);
    let m = lora::load(&p, &g, 1.0).unwrap();
    assert_eq!(m.mat(0, Q).unwrap().scale.to_bits(), (8.0f32 / (4.0f32).sqrt()).to_bits(), "rsLoRA: alpha / sqrt(r)");
    // alpha_pattern: the key matches the whole module name or its tail; the longest key wins
    let p = write_peft(&f.dir, &cfg_json(8.0, "\"alpha_pattern\":{\"q_proj\":16,\"model.layers.1.self_attn.q_proj\":32}"), &items);
    let m = lora::load(&p, &g, 1.0).unwrap();
    assert_eq!(m.mat(0, Q).unwrap().scale, 4.0, "the tail key q_proj: 16 / 4");
    assert_eq!(m.mat(1, Q).unwrap().scale, 8.0, "the full key wins: 32 / 4");
    assert_eq!(m.mat(0, K).unwrap().scale, 2.0, "a module with no key keeps lora_alpha");
}

#[test]
fn a44_peft_llama_rows_of_q_and_k_get_the_permutation_of_the_converter() {
    let f = Files::new("a44-llama");
    let base = f.path("b.gguf");
    // 2 heads of 4 values, 1 kv head: q has 8 rows, k has 4 rows
    dense_base(&base, "llama", 2, 1, 4);
    let mut s = 9;
    let items = dense_items(&mut s, 8, 4);
    let p = write_peft(&f.dir, &cfg_json(8.0, ""), &items);
    let g = lora::open_base(&base).unwrap();
    let ad = lora::load(&p, &g, 1.0).unwrap();
    let take = |b: &[f32], rows: &[usize]| -> Vec<f32> { rows.iter().flat_map(|r| b[r * 4..(r + 1) * 4].iter().copied()).collect() };
    // hand-derived orders of llama.cpp's `permute` (also the expectation of hfmodel::arch tests): q [0,2,1,3,4,6,5,7], k [0,2,1,3]
    let q = ad.mat(0, Q).unwrap();
    assert!(bits_eq(&q.b, &take(&items[0].b, &[0, 2, 1, 3, 4, 6, 5, 7])), "q rows are permuted");
    let k = ad.mat(0, K).unwrap();
    assert!(bits_eq(&k.b, &take(&items[1].b, &[0, 2, 1, 3])), "k rows are permuted with the kv head count");
    // v, o and the feed-forward matrices are not
    assert!(bits_eq(&ad.mat(0, V).unwrap().b, &items[2].b) && bits_eq(&ad.mat(0, GATE).unwrap().b, &items[4].b));
    // the same adapter for qwen2 is not permuted
    let base2 = f.path("b2.gguf");
    dense_base(&base2, "qwen2", 2, 1, 4);
    let ad2 = lora::load(&p, &lora::open_base(&base2).unwrap(), 1.0).unwrap();
    assert!(bits_eq(&ad2.mat(0, Q).unwrap().b, &items[0].b));
}

#[test]
fn a44_peft_phi3_fused_matrices_are_cut_into_their_parts() {
    let f = Files::new("a44-phi3");
    let base = f.path("b.gguf");
    // 2 heads, 2 kv heads of 4: qkv has 8 + 4 + 4... use 2 and 1 heads: q 8, k 4, v 4 rows; ffn 12, fused up has 24 rows
    mini_base(
        &base,
        "phi3",
        1,
        &[("attention.head_count", 2), ("attention.head_count_kv", 1), ("attention.key_length", 4), ("embedding_length", E as u32)],
        &[("blk.{l}.attn_qkv.weight", vec![E, 16]), ("blk.{l}.attn_output.weight", vec![8, E]), ("blk.{l}.ffn_up.weight", vec![E, 24]), ("blk.{l}.ffn_down.weight", vec![12, E])],
    );
    let mut s = 10;
    let items = vec![
        pt("model.layers.0.self_attn.qkv_proj", 4, E, 16, &mut s, 0.5),
        pt("model.layers.0.self_attn.o_proj", 4, 8, E, &mut s, 0.5),
        pt("model.layers.0.mlp.gate_up_proj", 4, E, 24, &mut s, 0.5),
        pt("model.layers.0.mlp.down_proj", 4, 12, E, &mut s, 0.5),
    ];
    let p = write_peft(&f.dir, &cfg_json(8.0, ""), &items);
    let ad = lora::load(&p, &lora::open_base(&base).unwrap(), 1.0).unwrap();
    let rows = |it: &Pt, a: usize, n: usize| it.b[a * 4..(a + n) * 4].to_vec();
    assert!(bits_eq(&ad.mat(0, Q).unwrap().b, &rows(&items[0], 0, 8)), "q = the first 8 rows");
    assert!(bits_eq(&ad.mat(0, K).unwrap().b, &rows(&items[0], 8, 4)), "k = the next 4");
    assert!(bits_eq(&ad.mat(0, V).unwrap().b, &rows(&items[0], 12, 4)), "v = the last 4");
    assert!(bits_eq(&ad.mat(0, GATE).unwrap().b, &rows(&items[2], 0, 12)) && bits_eq(&ad.mat(0, UP).unwrap().b, &rows(&items[2], 12, 12)), "gate then up");
    assert!(bits_eq(&ad.mat(0, Q).unwrap().a, &items[0].a), "the parts share A");
}

fn join_spec(base: &Path, adapter: &Path, scale: f32, out: &Path) -> crate::quantize::join::Spec {
    use crate::quantize::join::{Piece, Spec, Target};
    Spec {
        base: base.into(),
        adapters: vec![Piece { path: adapter.into(), scale, label: "ad".into() }],
        output: out.into(),
        target: Target::Same,
        imatrix: None,
        imatrix_name: String::new(),
        base_sha256: String::new(),
        threads: 2,
        slab_elems: 0,
    }
}

fn join_files(s: &crate::quantize::join::Spec) -> crate::quantize::join::Report {
    crate::quantize::join::run(s, &std::sync::atomic::AtomicBool::new(false), &mut |_, _| {}).unwrap_or_else(|e| panic!("join: {e}"))
}

/// The parts of a fused matrix go back to their own rows (`BURITI_PLANT_A70_JOIN=2` swaps k and v). The base is all zeros, so the joined tensor
/// IS the change: `scale * B A` of the whole fused matrix as the person's file has it.
#[test]
fn a70_join_writes_the_fused_matrices_of_phi3_row_by_row() {
    let f = Files::new("a70-phi3");
    let (base, out) = (f.path("b.gguf"), f.path("o.gguf"));
    mini_base(
        &base,
        "phi3",
        1,
        &[("attention.head_count", 2), ("attention.head_count_kv", 1), ("attention.key_length", 4), ("embedding_length", E as u32)],
        &[("blk.{l}.attn_qkv.weight", vec![E, 16]), ("blk.{l}.attn_output.weight", vec![8, E]), ("blk.{l}.ffn_up.weight", vec![E, 24]), ("blk.{l}.ffn_down.weight", vec![12, E])],
    );
    let mut s = 31;
    let items = vec![
        pt("model.layers.0.self_attn.qkv_proj", 4, E, 16, &mut s, 0.5),
        pt("model.layers.0.self_attn.o_proj", 4, 8, E, &mut s, 0.5),
        pt("model.layers.0.mlp.gate_up_proj", 4, E, 24, &mut s, 0.5),
        pt("model.layers.0.mlp.down_proj", 4, 12, E, &mut s, 0.5),
    ];
    let p = write_peft(&f.dir, &cfg_json(8.0, ""), &items);
    let r = join_files(&join_spec(&base, &p, 0.5, &out));
    assert_eq!((r.changed, r.copied), (4, 0));
    let g = lora::open_base(&out).unwrap();
    for (name, it) in ["attn_qkv", "attn_output", "ffn_up", "ffn_down"].iter().zip(&items) {
        let t = &g.tensors[&format!("blk.0.{name}.weight")];
        assert_eq!(t.dims, [it.inn, it.out], "{name}");
        for row in 0..it.out {
            for col in 0..it.inn {
                let want: f64 = (0..4).map(|k| it.b[row * 4 + k] as f64 * it.a[k * it.inn + col] as f64).sum::<f64>() * 0.5 * 8.0 / 4.0;
                let at = t.offset + (row * it.inn + col) * 4;
                let got = f32::from_le_bytes(g.mmap[at..at + 4].try_into().unwrap());
                assert!((got as f64 - want).abs() < 1e-5, "{name} row {row} column {col}: {got}, wanted {want}");
            }
        }
    }
}

/// A MoE model: the router and every expert land in their own rows of the merged tensors. An expert with no adapter keeps its bytes.
#[test]
fn a70_join_of_experts_and_router_equals_the_model_with_the_adapter() {
    let f = Files::new("a70-moe");
    let (plain, out) = (f.path("plain.gguf"), f.path("o.gguf"));
    write_moe_with(&spec(), &plain, &mut |_, _, _| {});
    // expert 5 is left out
    let items: Vec<It> = moe_items(33, 4, 0.25, 8.0, None).into_iter().filter(|i| i.ex != Some(5)).collect();
    let p = peft_of(&f.dir, &cfg_json(8.0, ""), &items);
    join_files(&join_spec(&plain, &p, 0.75, &out));
    let toks = prompt();
    let mut m = Model::load_with(&plain, false).unwrap();
    let before = logits_of(&m, &toks);
    assert!(m.attach_lora(&[(p, 0.75)]).is_empty());
    let want = logits_of(&m, &toks);
    drop(m);
    let got = logits_of(&Model::load_with(&out, false).unwrap(), &toks);
    let (d, effect) = (max_diff(&got, &want), max_diff(&before, &want));
    assert!(effect > 0.05, "the adapter changes nothing ({effect})");
    assert!(d < 5e-3, "the joined model and the adapter differ by {d} (the adapter moved the logits by {effect})");
    let (a, b) = (lora::open_base(&plain).unwrap(), lora::open_base(&out).unwrap());
    let name = "blk.1.ffn_up_exps.weight";
    let (ta, tb) = (&a.tensors[name], &b.tensors[name]);
    let one = ta.dims[0] * ta.dims[1] * 4;
    let of = |g: &crate::native::gguf::Gguf, o: usize, e: usize| g.mmap[o + e * one..o + (e + 1) * one].to_vec();
    assert!(of(&a, ta.offset, 5) == of(&b, tb.offset, 5), "expert 5 has no adapter and changed");
    assert!(of(&a, ta.offset, 4) != of(&b, tb.offset, 4), "expert 4 has an adapter and did not change");
}

// ------------------------------------------------------------------------------------------------------------------
// refusals
// ------------------------------------------------------------------------------------------------------------------

fn moe_mini(path: &Path, arch: &str) {
    mini_base(
        path,
        arch,
        2,
        &[("attention.head_count", 2), ("attention.head_count_kv", 1), ("attention.key_length", 4), ("embedding_length", E as u32), ("expert_count", 4)],
        &[
            ("blk.{l}.attn_q.weight", vec![E, 8]),
            ("blk.{l}.attn_k.weight", vec![E, 4]),
            ("blk.{l}.ffn_gate_inp.weight", vec![E, 4]),
            ("blk.{l}.ffn_gate_exps.weight", vec![E, 6, 4]),
            ("blk.{l}.ffn_up_exps.weight", vec![E, 6, 4]),
            ("blk.{l}.ffn_down_exps.weight", vec![6, E, 4]),
        ],
    );
}

#[test]
fn a44_peft_refuses_what_it_cannot_apply_with_a_coded_error() {
    let f = Files::new("a44-refuse");
    let base = f.path("b.gguf");
    moe_mini(&base, "olmoe");
    let g = lora::open_base(&base).unwrap();
    let mut s = 11;
    let ok = |s: &mut u64| vec![pt("model.layers.0.self_attn.q_proj", 4, E, 8, s, 0.5), pt("model.layers.0.mlp.experts.3.gate_proj", 4, E, 6, s, 0.5)];
    let try_cfg = |cfg: &str, items: &[Pt]| -> String { err(lora::load(&write_peft(&f.dir, cfg, items), &g, 1.0)) };
    // the baseline loads
    assert!(lora::load(&write_peft(&f.dir, &cfg_json(8.0, ""), &ok(&mut s)), &g, 1.0).is_ok());
    for (extra, what) in [
        ("\"use_dora\":true", "err_lora_peft_unsupported"),
        ("\"alora_invocation_tokens\":[1,2]", "err_lora_peft_unsupported"),
        ("\"lora_bias\":true", "err_lora_peft_unsupported"),
        ("\"fan_in_fan_out\":true", "err_lora_peft_unsupported"),
        ("\"bias\":\"all\"", "err_lora_peft_unsupported"),
        ("\"modules_to_save\":[\"lm_head\"]", "err_lora_peft_unsupported"),
        ("\"peft_type\":\"IA3\"", "err_lora_peft_unsupported"),
        ("\"target_parameters\":[\"experts.gate_up_proj\"]", "err_lora_peft_fused"),
    ] {
        // a duplicate "peft_type" key is not valid for PEFT: the IA3 case replaces the whole config
        let cfg = if extra.starts_with("\"peft_type") { format!("{{{extra},\"r\":4,\"lora_alpha\":8}}") } else { cfg_json(8.0, extra) };
        assert_eq!(try_cfg(&cfg, &ok(&mut s)), what, "{extra}");
    }
    assert_eq!(try_cfg("{\"peft_type\":\"LORA\",\"r\":4}", &ok(&mut s)), "err_lora_peft_config", "no lora_alpha");
    assert_eq!(try_cfg("not json", &ok(&mut s)), "err_lora_peft_config");
    // no adapter_config.json at all
    let lone = Files::new("a44-lone");
    let p = write_peft(&lone.dir, &cfg_json(8.0, ""), &ok(&mut s));
    std::fs::remove_file(lone.dir.join("adapter_config.json")).unwrap();
    assert_eq!(err(lora::load(&p, &g, 1.0)), "err_lora_peft_config");
    // targets
    let bad = |m: &str| vec![pt(m, 4, E, 8, &mut 5u64, 0.5)];
    for m in ["model.layers.0.mlp.shared_expert.gate_proj", "model.embed_tokens", "lm_head", "model.layers.0.self_attn.q_norm", "model.layers.0.mlp.experts.1.w1"] {
        assert_eq!(try_cfg(&cfg_json(8.0, ""), &bad(m)), "err_lora_peft_target", "{m}");
    }
    // shapes, layer and expert ranges against the base
    assert_eq!(try_cfg(&cfg_json(8.0, ""), &[pt("model.layers.0.self_attn.q_proj", 4, E, 9, &mut s, 0.5)]), "err_lora_shape");
    assert_eq!(try_cfg(&cfg_json(8.0, ""), &[pt("model.layers.5.self_attn.q_proj", 4, E, 8, &mut s, 0.5)]), "err_lora_missing_tensor");
    assert_eq!(try_cfg(&cfg_json(8.0, ""), &[pt("model.layers.0.mlp.experts.4.gate_proj", 4, E, 6, &mut s, 0.5)]), "err_lora_shape", "expert 4 of 4");
    assert_eq!(try_cfg(&cfg_json(8.0, ""), &[pt("model.layers.0.mlp.experts.0.down_proj", 4, E, 6, &mut s, 0.5)]), "err_lora_shape", "down has 6 inputs");
    assert_eq!(try_cfg(&cfg_json(8.0, ""), &[pt("model.layers.0.mlp.gate_proj", 4, E, 6, &mut s, 0.5)]), "err_lora_missing_tensor", "a dense name on a MoE layer");
    // an architecture whose row layout is not handled
    let gb = f.path("g.gguf");
    moe_mini(&gb, "granitemoe");
    assert_eq!(err(lora::load(&write_peft(&f.dir, &cfg_json(8.0, ""), &ok(&mut s)), &lora::open_base(&gb).unwrap(), 1.0)), "err_lora_peft_arch");
    // llama.cpp reads GGUF adapters only
    let p = write_peft(&f.dir, &cfg_json(8.0, ""), &ok(&mut s));
    assert_eq!(code_of(&lora::inspect_against(&p, &g, false).err().unwrap()), "err_lora_peft_engine");
    assert!(lora::inspect_against(&p, &g, true).is_ok());
    // valid_path accepts the safetensors file, nothing else new
    assert!(lora::valid_path(&p.display().to_string()) && !lora::valid_path("relative.safetensors") && !lora::valid_path("/x/y.bin"));
}

#[test]
fn a44_peft_a_file_that_is_not_an_adapter_is_an_error_never_a_panic() {
    let f = Files::new("a44-garbage");
    let base = f.path("b.gguf");
    moe_mini(&base, "olmoe");
    let g = lora::open_base(&base).unwrap();
    std::fs::write(f.dir.join("adapter_config.json"), cfg_json(8.0, "")).unwrap();
    let p = f.path("adapter_model.safetensors");
    for junk in [vec![], vec![1u8; 5], vec![255u8; 64], b"\x10\0\0\0\0\0\0\0{\"a\":1}".to_vec()] {
        std::fs::write(&p, &junk).unwrap();
        assert!(lora::load(&p, &g, 1.0).is_err());
    }
    // a tensor that is not a LoRA matrix, a half pair, an integer matrix
    let items = vec![pt("model.layers.0.self_attn.q_proj", 4, E, 8, &mut 3, 0.5)];
    let good = write_peft(&f.dir, &cfg_json(8.0, ""), &items);
    assert!(lora::load(&good, &g, 1.0).is_ok());
    write_safetensors(&p, &[("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", StDtype::F32, &[4, E], &bytes(&items[0].a))], None);
    assert_eq!(err(lora::load(&p, &g, 1.0)), "err_lora_unpaired");
    write_safetensors(&p, &[("some.other.weight", StDtype::F32, &[2], &bytes(&[1.0, 2.0]))], None);
    assert_eq!(err(lora::load(&p, &g, 1.0)), "err_lora_peft_tensor");
    write_safetensors(&p, &[("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", StDtype::I64, &[4, E], &vec![0u8; 4 * E * 8]), ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", StDtype::F32, &[8, 4], &bytes(&[0.0; 32]))], None);
    assert_eq!(err(lora::load(&p, &g, 1.0)), "err_lora_dtype");
}

// ------------------------------------------------------------------------------------------------------------------
// a whole MoE model: the adapter against the merged reference
// ------------------------------------------------------------------------------------------------------------------

struct It {
    pt: Pt,
    gname: String,
    ex: Option<usize>,
    /// the alpha this module must be scaled with
    alpha: f32,
}

const NE: usize = 8;

/// An adapter over the attention, the router and every expert of both layers of `MoeSpec::small` (64 wide, 8 experts of 96).
fn moe_items(seed: u64, rank: usize, amp: f32, alpha: f32, special: Option<(&str, f32)>) -> Vec<It> {
    let mut s = seed;
    let mut v = Vec::new();
    let (e, qd, kvd, ff) = (64usize, 64usize, 32usize, 96usize);
    let mut push = |module: String, gname: String, ex: Option<usize>, inn: usize, out: usize, s: &mut u64| {
        let a = special.filter(|(m, _)| module == *m || module.ends_with(&format!(".{m}"))).map_or(alpha, |(_, a)| a);
        v.push(It { pt: pt(&module, rank, inn, out, s, amp), gname, ex, alpha: a });
    };
    for l in 0..2 {
        for (m, g, i, o) in [("self_attn.q_proj", "attn_q", e, qd), ("self_attn.k_proj", "attn_k", e, kvd), ("self_attn.v_proj", "attn_v", e, kvd), ("self_attn.o_proj", "attn_output", qd, e)] {
            push(format!("model.layers.{l}.{m}"), format!("blk.{l}.{g}.weight"), None, i, o, &mut s);
        }
        push(format!("model.layers.{l}.mlp.gate"), format!("blk.{l}.ffn_gate_inp.weight"), None, e, NE, &mut s);
        for ex in 0..NE {
            for (m, g, i, o) in [("gate_proj", "ffn_gate_exps", e, ff), ("up_proj", "ffn_up_exps", e, ff), ("down_proj", "ffn_down_exps", ff, e)] {
                push(format!("model.layers.{l}.mlp.experts.{ex}.{m}"), format!("blk.{l}.{g}.weight"), Some(ex), i, o, &mut s);
            }
        }
    }
    v
}

fn spec() -> MoeSpec {
    MoeSpec::small(Gt::F32, Gt::F32, Gt::F32, QkNorm::PerHead)
}

/// The model written with `scale * B A` added to the matrices the adapter changes.
fn write_merged(path: &Path, items: &[It], rank: usize, rslora: bool) {
    let mut tw = |name: &str, dims: &[usize], vals: &mut Vec<f32>| {
        for it in items.iter().filter(|i| i.gname == name) {
            let p = &it.pt;
            let scale = if rslora { it.alpha as f64 / (rank as f64).sqrt() } else { it.alpha as f64 / rank as f64 };
            let off = it.ex.map_or(0, |e| e * p.out * p.inn);
            assert_eq!(dims[0], p.inn);
            for row in 0..p.out {
                for col in 0..p.inn {
                    let d: f64 = (0..rank).map(|k| p.b[row * rank + k] as f64 * p.a[k * p.inn + col] as f64).sum();
                    vals[off + row * p.inn + col] += (scale * d) as f32;
                }
            }
        }
    };
    write_moe_with(&spec(), path, &mut tw);
}

fn logits_of(m: &Model, toks: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(128);
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == toks.len());
    }
    s.logits.clone()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn peft_of(dir: &Path, cfg: &str, items: &[It]) -> PathBuf {
    let refs: Vec<Pt> = items.iter().map(|i| Pt { module: i.pt.module.clone(), rank: i.pt.rank, inn: i.pt.inn, out: i.pt.out, a: i.pt.a.clone(), b: i.pt.b.clone() }).collect();
    write_peft(dir, cfg, &refs)
}

fn check_against_merged(tag: &str, cfg_extra: &str, rslora: bool, special: Option<(&str, f32)>) {
    let f = Files::new(tag);
    let (rank, alpha) = (4usize, 8.0f32);
    let items = moe_items(21, rank, 0.25, alpha, special);
    let (plain, merged) = (f.path("plain.gguf"), f.path("merged.gguf"));
    write_moe_with(&spec(), &plain, &mut |_, _, _| {});
    write_merged(&merged, &items, rank, rslora);
    let adapter = peft_of(&f.dir, &cfg_json(alpha as f64, cfg_extra), &items);
    let toks = prompt();
    let base = logits_of(&Model::load_with(&plain, false).unwrap(), &toks);
    let want = logits_of(&Model::load_with(&merged, false).unwrap(), &toks);
    let mut m = Model::load_with(&plain, false).unwrap();
    let skipped = m.attach_lora(&[(adapter.clone(), 1.0)]);
    assert!(skipped.is_empty(), "the adapter was not applied: {skipped:?}");
    let got = logits_of(&m, &toks);
    // the adapter is not invisible, and it gives what merging gives (the sums differ only in their order)
    assert!(max_diff(&base, &want) > 0.05, "the adapter changes nothing: the test would pass for any bug ({})", max_diff(&base, &want));
    let d = max_diff(&got, &want);
    assert!(d < 5e-3, "{tag}: adapter and merged model differ by {d} (the adapter moved the logits by {})", max_diff(&base, &want));
}

#[test]
fn a44_moe_adapter_on_attention_router_and_experts_equals_the_merged_model() {
    check_against_merged("a44-moe-plain", "", false, None);
}

#[test]
fn a44_moe_adapter_with_rslora_and_alpha_pattern_equals_the_merged_model() {
    // one expert module with its own alpha (the key is the tail of the module name), the rest with rsLoRA scaling
    check_against_merged("a44-moe-rs", "\"use_rslora\":true,\"alpha_pattern\":{\"experts.3.down_proj\":16}", true, Some(("experts.3.down_proj", 16.0)));
}

#[test]
fn a44_moe_adapter_batches_equal_token_by_token_strictly() {
    let f = Files::new("a44-moe-strict");
    let items = moe_items(22, 4, 0.25, 8.0, None);
    let plain = f.path("plain.gguf");
    write_moe_with(&spec(), &plain, &mut |_, _, _| {});
    let adapter = peft_of(&f.dir, &cfg_json(8.0, ""), &items);
    let mut m = Model::load_with(&plain, false).unwrap();
    assert!(m.attach_lora(&[(adapter, 0.75)]).is_empty());
    assert_batches_equal_sequential(&m, "moe adapter").unwrap();
}

#[test]
fn a44_moe_adapter_is_applied_by_the_engine_only_to_the_layers_it_names() {
    // an adapter on layer 1 only leaves layer 0 alone: the same logits as a model whose layer 1 alone is merged
    let f = Files::new("a44-moe-layer");
    let all = moe_items(23, 4, 0.25, 8.0, None);
    let only1: Vec<It> = all.into_iter().filter(|i| i.pt.module.starts_with("model.layers.1.")).collect();
    let (plain, merged) = (f.path("plain.gguf"), f.path("merged.gguf"));
    write_moe_with(&spec(), &plain, &mut |_, _, _| {});
    write_merged(&merged, &only1, 4, false);
    let adapter = peft_of(&f.dir, &cfg_json(8.0, ""), &only1);
    let toks = prompt();
    let want = logits_of(&Model::load_with(&merged, false).unwrap(), &toks);
    let mut m = Model::load_with(&plain, false).unwrap();
    assert!(m.attach_lora(&[(adapter, 1.0)]).is_empty());
    assert!(max_diff(&logits_of(&m, &toks), &want) < 5e-3);
    let info = lora::inspect_against(&m_path_of(&f), &lora::open_base(&plain).unwrap(), true).unwrap();
    assert_eq!(info.layers, 1);
    assert!(info.targets.contains(&"ffn_exps".to_string()) && info.targets.contains(&"ffn_gate_inp".to_string()));
}

fn m_path_of(f: &Files) -> PathBuf {
    f.path("adapter_model.safetensors")
}

/// With real files (not run by default): BURITI_TEST_MODEL = an OLMoE 1B-7B GGUF, BURITI_TEST_PEFT = a PEFT adapter file for it with expert modules
/// (AManzoni/olmoe_gsm8k_s42_hotk16: 16 layers, 16 "hot" experts per layer with gate, up and down, the router and the attention, r 32). The adapter
/// was trained on OLMoE-1B-7B-0924 and a model of the same shapes (the 0125 Instruct) is accepted: what is checked is that the real names and
/// shapes load, that the engine applies the experts and the router (the logits move, stay finite) and that the batch path equals the token path
/// bit for bit with real weights. It does NOT show that the adapter does what its author trained it for.
#[test]
#[ignore]
fn a44_real_olmoe_expert_adapter_loads_runs_and_batches_equal_sequential() {
    let (Ok(model), Ok(adapter)) = (std::env::var("BURITI_TEST_MODEL"), std::env::var("BURITI_TEST_PEFT")) else {
        eprintln!("skipped: set BURITI_TEST_MODEL and BURITI_TEST_PEFT");
        return;
    };
    let (model, adapter) = (PathBuf::from(model), PathBuf::from(adapter));
    let info = lora::inspect_against(&adapter, &lora::open_base(&model).unwrap(), true).unwrap();
    eprintln!("{info:?}");
    assert_eq!(info.arch, "olmoe");
    assert!(info.targets.contains(&"ffn_exps".to_string()) && info.targets.contains(&"ffn_gate_inp".to_string()), "{:?}", info.targets);
    let toks = prompt();
    let base = logits_of(&Model::load_with(&model, false).unwrap(), &toks);
    let mut m = Model::load_with(&model, false).unwrap();
    let skipped = m.attach_lora(&[(adapter, 1.0)]);
    assert!(skipped.is_empty(), "{skipped:?}");
    let with = logits_of(&m, &toks);
    assert!(with.iter().all(|x| x.is_finite()), "non-finite logits with the adapter");
    let d = max_diff(&base, &with);
    eprintln!("the adapter moves the logits by up to {d}");
    assert!(d > 1e-3, "the adapter changed nothing ({d})");
    let top = |v: &[f32]| -> usize { v.iter().enumerate().fold(0, |b, (i, x)| if *x > v[b] { i } else { b }) };
    eprintln!("top-1 token without the adapter {} and with it {}", top(&base), top(&with));
    assert_batches_equal_sequential(&m, "real olmoe with expert adapter").unwrap();
}
