//! "Join into one file" (ROADMAP 137, `quantize::join`) on the synthetic models of `lora_tests.rs`: the joined file run by the engine against
//! the base with the adapters attached, the bytes that must not change, the types, the measure of what the rounding loses, the
//! importance matrix, the metadata and the cancel. The fused matrices of Phi-3 and the experts are in `lora_peft_tests.rs`.
//! Plants (`BURITI_PLANT_A70_JOIN=<n>`): 1 and 5 `a70_join_equals_the_base_with_its_adapters`, 3 `a70_join_uses_the_importance_matrix`,
//! 4 `a70_join_keeps_the_metadata_and_says_it_is_joined`, 6 `a70_join_does_not_depend_on_threads_or_slabs`,
//! 7 `a70_join_measures_what_the_rounding_loses`, 8 `a70_join_cancelled_leaves_nothing`. 9 to 12 are in `../lora_join_tests.rs` and
//! `../lora_child_tests.rs`, 2 in `lora_peft_tests.rs`.

use super::*;
use crate::native::gguf::Gguf;
use crate::quantize::{
    imatrix,
    join::{self, Piece, Report, Spec, Target},
};
use std::{path::Path, sync::atomic::AtomicBool};

const Q4_0: u32 = 2;
const IQ2_XXS: u32 = 16;
const IQ4_XS: u32 = 23;

fn spec(base: &Path, ads: &[(&Path, f32)], out: &Path, target: Target) -> Spec {
    Spec {
        base: base.into(),
        adapters: ads.iter().map(|(p, s)| Piece { path: p.to_path_buf(), scale: *s, label: p.file_stem().unwrap().to_string_lossy().into_owned() }).collect(),
        output: out.into(),
        target,
        imatrix: None,
        imatrix_name: String::new(),
        base_sha256: "ab".repeat(32),
        threads: 2,
        slab_elems: 0,
    }
}

fn go(s: &Spec) -> Report {
    let plan = join::plan(s).unwrap_or_else(|e| panic!("plan: {e}"));
    let r = join::run(s, &AtomicBool::new(false), &mut |_, _| {}).unwrap_or_else(|e| panic!("join: {e}"));
    assert_eq!((plan.output_bytes, plan.changed, plan.copied), (r.output_bytes, r.changed, r.copied), "the plan promised another file");
    assert_eq!(std::fs::metadata(&s.output).unwrap().len(), r.output_bytes);
    r
}

/// The bytes and the type of a tensor.
fn raw(path: &Path, name: &str) -> (u32, Vec<u8>) {
    let g = Gguf::open(path).unwrap();
    let t = &g.tensors[name];
    let n: usize = t.dims.iter().product();
    let (be, bb) = Gguf::dtype_of(t).unwrap().block();
    (t.ggml_type, g.mmap[t.offset..t.offset + n / be * bb].to_vec())
}

/// The values of a tensor.
fn floats(path: &Path, name: &str) -> Vec<f32> {
    let g = Gguf::open(path).unwrap();
    let t = &g.tensors[name];
    let d = Gguf::dtype_of(t).unwrap();
    let (be, bb) = d.block();
    let row = t.dims[0] / be * bb;
    let rows: usize = t.dims[1..].iter().product();
    let mut out = vec![0f32; t.dims[0] * rows];
    for (r, o) in out.chunks_exact_mut(t.dims[0]).enumerate() {
        crate::native::quant::dequant_row(d, &g.mmap[t.offset + r * row..t.offset + (r + 1) * row], o);
    }
    out
}

/// The weights as the file holds them (after the rounding of the base).
fn as_stored(path: &Path, like: &Weights) -> Weights {
    like.iter().map(|(n, r, c, _)| (n.clone(), *r, *c, floats(path, n))).collect()
}

/// `(kept, noise)` worked out from the two files and the change in f64, the definition of `Report` written a second time.
fn measured(base: &Path, joined: &Path, like: &Weights, ads: &[(&AdData, f32)]) -> (f64, f64) {
    let old = as_stored(base, like);
    let want = merged(&old, ads, true, None);
    let got = as_stored(joined, like);
    let (mut w2, mut e2, mut dot) = (0f64, 0f64, 0f64);
    for ((o, w), g) in old.iter().zip(&want).zip(&got) {
        for ((o, w), g) in o.3.iter().zip(&w.3).zip(&g.3) {
            let d = *w as f64 - *o as f64;
            w2 += d * d;
            e2 += (*g as f64 - *w as f64).powi(2);
            dot += d * (*g as f64 - *o as f64);
        }
    }
    (dot / w2, (e2 / w2).sqrt())
}

#[test]
fn a70_join_equals_the_base_with_its_adapters() {
    for arch in ARCHS {
        let f = Files::new("a70-join");
        let base = base_weights(arch, 11);
        let (a1, a2) = (make_adapter(4, 8.0, 5, 0.6, &[F16, F32, BF16], false), make_adapter(3, 6.0, 6, 0.5, &[F32], false));
        let (pb, p1, p2, out) = (f.path("base.gguf"), f.path("one.gguf"), f.path("two.gguf"), f.path("joined.gguf"));
        write_base(&base, F32, arch, &pb);
        write_adapter(&a1, arch, &p1);
        write_adapter(&a2, arch, &p2);
        let r = go(&spec(&pb, &[(&p1, 0.75), (&p2, 0.5)], &out, Target::Same));
        assert_eq!((r.changed, r.copied), (7 * L, base.len() - 7 * L), "{r:?}");
        assert!((r.kept - 1.0).abs() < 1e-4 && r.noise < 1e-4 && r.warnings.is_empty(), "float weights lose nothing: {r:?}");
        let toks = prompt();
        let (m_base, m_join) = (Model::load_with(&pb, false).unwrap(), Model::load_with(&out, false).unwrap());
        let m_lora = load_with_adapters(&pb, &[(p1.clone(), 0.75), (p2.clone(), 0.5)], false);
        let (lb, lj, ll) = (logits_each(&m_base, &toks), logits_each(&m_join, &toks), logits_each(&m_lora, &toks));
        let (err, effect) = (max_diff(&lj, &ll), max_diff(&lb, &ll));
        eprintln!("[{arch}] joined vs attached: {err:.2e}; the adapters move the logits by {effect:.3}");
        assert!(err < TOL_MERGED, "{arch}: the joined file differs from the base with its adapters by {err}");
        assert!(effect > 50.0 * TOL_MERGED, "{arch}: the adapters have no visible effect ({effect})");
        // the tensors no adapter touches are the same bytes
        for (n, ..) in base.iter().filter(|t| !t.0.starts_with("blk.") || t.0.contains("norm")) {
            assert!(raw(&pb, n) == raw(&out, n), "{n} changed");
        }
    }
}

#[test]
fn a70_join_does_not_depend_on_threads_or_slabs() {
    let f = Files::new("a70-slabs");
    let base = base_weights("qwen2", 12);
    let ad = make_adapter(4, 8.0, 7, 0.6, &[F32], false);
    let (pb, pa) = (f.path("base.gguf"), f.path("ad.gguf"));
    write_base(&base, Q4_0, "qwen2", &pb);
    write_adapter(&ad, "qwen2", &pa);
    let mut files = Vec::new();
    for (i, (threads, slab)) in [(1, 0), (3, 0), (1, 5 * E), (4, 7 * E)].into_iter().enumerate() {
        let mut s = spec(&pb, &[(&pa, 1.0)], &f.path(&format!("o{i}.gguf")), Target::Same);
        (s.threads, s.slab_elems) = (threads, slab);
        go(&s);
        files.push(std::fs::read(&s.output).unwrap());
    }
    assert!(files.iter().all(|b| *b == files[0]), "the bytes depend on the threads or on the slabs");
}

#[test]
fn a70_join_measures_what_the_rounding_loses() {
    let f = Files::new("a70-loss");
    let base = base_weights("qwen2", 13);
    let (big, small) = (make_adapter(4, 8.0, 8, 0.6, &[F32], false), make_adapter(4, 8.0, 9, 0.05, &[F32], false));
    let (p8, p4, pbig, psmall) = (f.path("q8.gguf"), f.path("q4.gguf"), f.path("big.gguf"), f.path("small.gguf"));
    write_base(&base, Q8_0, "qwen2", &p8);
    write_base(&base, Q4_0, "qwen2", &p4);
    write_adapter(&big, "qwen2", &pbig);
    write_adapter(&small, "qwen2", &psmall);
    let near = |r: &Report, m: (f64, f64), what: &str| {
        eprintln!("{what}: kept {:.4}, noise {:.4} (from the files: {:.4}, {:.4})", r.kept, r.noise, m.0, m.1);
        assert!((r.kept - m.0).abs() < 1e-2 && (r.noise - m.1).abs() < 1e-2 * m.1.max(1.0), "{what}: the report says {r:?}, the files say {m:?}");
    };
    // a big change in 8 bits: all of it is there, with a little noise
    let o = f.path("o1.gguf");
    let r = go(&spec(&p8, &[(&pbig, 1.0)], &o, Target::Same));
    near(&r, measured(&p8, &o, &base, &[(&big, 1.0)]), "big change, Q8_0");
    assert!(r.kept > 0.99 && r.noise > 1e-4 && r.warnings.is_empty(), "{r:?}");
    assert_eq!(raw(&o, "blk.0.attn_q.weight").0, Q8_0);
    // a tiny change in 4 bits: the old value is on the grid, so the rounding puts it back, and the report says so
    let o = f.path("o2.gguf");
    let s = spec(&p4, &[(&psmall, 1.0)], &o, Target::Same);
    assert!(join::plan(&s).unwrap().lossy);
    let r = go(&s);
    near(&r, measured(&p4, &o, &base, &[(&small, 1.0)]), "tiny change, Q4_0");
    assert!(r.kept < join::KEPT_LOW, "{r:?}");
    assert_eq!(r.warnings.len(), 1);
    assert_eq!(code(&r.warnings[0]), "warn_lora_join_lost");
    // the same change with the changed parts in 8 bits or 16-bit float survives
    for (t, ty, least) in [(Target::Q8, Q8_0, 0.9), (Target::F16, F16, 0.99)] {
        let o = f.path(&format!("o3-{}.gguf", t.name()));
        let s = spec(&p4, &[(&psmall, 1.0)], &o, t);
        let plan = join::plan(&s).unwrap();
        assert!(!plan.lossy && plan.types == [t.name()], "{plan:?}");
        let r = go(&s);
        near(&r, measured(&p4, &o, &base, &[(&small, 1.0)]), t.name());
        assert!(r.kept > least && r.output_bytes > r.input_bytes, "{r:?}");
        assert_eq!(raw(&o, "blk.1.ffn_down.weight").0, ty);
        assert!(raw(&o, "token_embd.weight") == raw(&p4, "token_embd.weight"));
        Model::load_with(&o, false).unwrap();
    }
}

#[test]
fn a70_join_uses_the_importance_matrix() {
    let f = Files::new("a70-im");
    let base = base_weights("qwen2", 14);
    let ad = make_adapter(4, 8.0, 10, 0.3, &[F32], false);
    let (pb, pa, pi) = (f.path("base.gguf"), f.path("ad.gguf"), f.path("m.imatrix.gguf"));
    write_base(&base, Q4_0, "qwen2", &pb);
    write_adapter(&ad, "qwen2", &pa);
    // the first four columns of every block matter a thousand times more
    let weight = |c: usize| if c % 32 < 4 { 1000.0f32 } else { 1.0 };
    let mut im = imatrix::Imatrix { chunks: 1, dataset: "test".into(), ..Default::default() };
    for i in 0..L {
        for (n, _, cols) in targets(i) {
            im.entries.insert(n, imatrix::Entry { sums: (0..cols).map(weight).collect(), counts: vec![1] });
        }
    }
    imatrix::write_gguf(&pi, &im).unwrap();
    let plain = spec(&pb, &[(&pa, 1.0)], &f.path("plain.gguf"), Target::Same);
    let mut with = spec(&pb, &[(&pa, 1.0)], &f.path("with.gguf"), Target::Same);
    (with.imatrix, with.imatrix_name) = (Some(pi), "m.imatrix.gguf".into());
    assert!(join::plan(&with).unwrap().uses_imatrix);
    go(&plain);
    go(&with);
    // the error of the columns that matter is smaller with the matrix
    let want = merged(&as_stored(&pb, &base), &[(&ad, 1.0)], true, None);
    let err = |p: &Path| -> f64 {
        let got = as_stored(p, &base);
        want.iter().zip(&got).filter(|(w, _)| w.0.starts_with("blk.") && !w.0.contains("norm")).map(|(w, g)| w.3.iter().zip(&g.3).enumerate().filter(|(i, _)| (i % w.2) % 32 < 4).map(|(_, (a, b))| (*a as f64 - *b as f64).powi(2)).sum::<f64>()).sum()
    };
    let (e0, e1) = (err(&plain.output), err(&with.output));
    eprintln!("squared error of the columns that matter: {e0:.4} without the matrix, {e1:.4} with it");
    assert!(e1 < 0.8 * e0, "the importance matrix changed nothing: {e0} and {e1}");
    assert_eq!(join::joined(&with.output).unwrap().imatrix, "m.imatrix.gguf");
}

#[test]
fn a70_join_keeps_the_metadata_and_says_it_is_joined() {
    let f = Files::new("a70-meta");
    let base = base_weights("llama", 15);
    let ad = make_adapter(2, 4.0, 11, 0.4, &[F32], false);
    let (pb, pa, pc, o1, o2) = (f.path("base.gguf"), f.path("Poems.gguf"), f.path("Style.gguf"), f.path("o1.gguf"), f.path("o2.gguf"));
    write_base(&base, Q4_0, "llama", &pb);
    write_adapter(&ad, "llama", &pa);
    write_adapter(&ad, "llama", &pc);
    go(&spec(&pb, &[(&pa, 0.5)], &o1, Target::Same));
    let (gb, g1) = (Gguf::open(&pb).unwrap(), Gguf::open(&o1).unwrap());
    // everything the base says is still there: architecture, tokenizer, sizes
    for (k, v) in &gb.meta {
        assert_eq!(format!("{v:?}"), format!("{:?}", g1.meta.get(k).unwrap_or_else(|| panic!("{k} is gone"))), "{k}");
    }
    assert_eq!(g1.meta["general.name"].as_str(), Some("base (joined with Poems x0.5)"));
    let j = join::joined(&o1).unwrap();
    assert_eq!((j.base.as_str(), j.adapters.as_str(), j.target.as_str(), j.base_sha256.as_str()), ("base.gguf", "Poems x0.5", "same", "ab".repeat(32).as_str()));
    assert!(j.by.starts_with("Buriti ") && j.imatrix.is_empty());
    assert!(join::joined(&pb).is_none(), "the base is not a joined file");
    // joined again: the first adapter stays in the list, and a higher type changes the type of the file
    go(&spec(&o1, &[(&pc, 1.0)], &o2, Target::Q8));
    let g2 = Gguf::open(&o2).unwrap();
    assert_eq!(join::joined(&o2).unwrap().adapters, "Poems x0.5, Style");
    assert_eq!(g2.meta["general.name"].as_str(), Some("base (joined with Poems x0.5) (joined with Style)"));
    assert_eq!(g2.u64("general.file_type").ok(), g1.u64("general.file_type").ok().map(|_| 7));
}

#[test]
fn a70_join_cancelled_leaves_nothing() {
    let f = Files::new("a70-cancel");
    let base = base_weights("qwen2", 16);
    let ad = make_adapter(2, 4.0, 12, 0.4, &[F32], false);
    let (pb, pa, out) = (f.path("base.gguf"), f.path("ad.gguf"), f.path("o.gguf"));
    write_base(&base, Q8_0, "qwen2", &pb);
    write_adapter(&ad, "qwen2", &pa);
    let s = spec(&pb, &[(&pa, 1.0)], &out, Target::Same);
    let cancel = AtomicBool::new(false);
    let mut seen = Vec::new();
    let e = join::run(&s, &cancel, &mut |done, total| {
        seen.push((done, total));
        if done > total / 2 {
            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    })
    .unwrap_err();
    assert_eq!(code(&e), "err_quant_cancelled");
    assert!(seen.len() > 2 && seen.windows(2).all(|w| w[0].0 <= w[1].0), "the progress goes up: {seen:?}");
    let left: Vec<String> = std::fs::read_dir(&f.dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("o.")).collect();
    assert!(left.is_empty(), "files left behind: {left:?}");
    // an output that exists, or that is the base, is never written over
    std::fs::write(&out, b"mine").unwrap();
    assert_eq!(code(&join::run(&s, &AtomicBool::new(false), &mut |_, _| {}).unwrap_err()), "err_quant_output_exists");
    assert_eq!(std::fs::read(&out).unwrap(), b"mine");
    assert_eq!(code(&join::run(&spec(&pb, &[(&pa, 1.0)], &pb, Target::Same), &AtomicBool::new(false), &mut |_, _| {}).unwrap_err()), "err_quant_same_file");
}

#[test]
fn a70_join_refuses_what_it_cannot_do() {
    let f = Files::new("a70-refuse");
    let (pb, pa, out) = (f.path("base.gguf"), f.path("ad.gguf"), f.path("o.gguf"));
    write_base(&base_weights("qwen2", 17), Q8_0, "qwen2", &pb);
    write_adapter(&make_adapter(2, 4.0, 13, 0.4, &[F32], false), "qwen2", &pa);
    let refused = |s: &Spec| code(&join::plan(s).map(|_| ()).unwrap_err());
    assert_eq!(refused(&spec(&pb, &[], &out, Target::Same)), "err_lora_join_none");
    for bad in [0.0, -1.0, f32::NAN, 1e9] {
        assert_eq!(refused(&spec(&pb, &[(&pa, bad)], &out, Target::Same)), "err_lora_join_scale", "{bad}");
    }
    let many: Vec<(&Path, f32)> = (0..=crate::native::lora::MAX_ADAPTERS).map(|_| (pa.as_path(), 1.0)).collect();
    assert_eq!(refused(&spec(&pb, &many, &out, Target::Same)), "err_lora_join_many");
    assert_eq!(code(&Target::parse("Q3_K").unwrap_err()), "err_lora_join_target");
    assert_eq!((Target::parse(""), Target::parse("q8_0"), Target::parse("f16")), (Ok(Target::Same), Ok(Target::Q8), Ok(Target::F16)));

    // a base in a format of 256 values: only the header matters for the plan
    let one = |ty: u32, block_bytes: usize, path: &Path| {
        let mut h = W::default();
        h.str("general.architecture", "qwen2");
        h.u32("qwen2.block_count", 1);
        h.u32("qwen2.embedding_length", 256);
        h.u32("qwen2.attention.head_count", 2);
        h.u32("qwen2.attention.head_count_kv", 2);
        write_gguf(&h, &[Tn { name: "blk.0.attn_q.weight".into(), dims: vec![256, 8], ty, data: vec![0u8; 8 * block_bytes] }], path);
    };
    let ad = AdData { rank: 2, alpha: 2.0, mats: vec![AdMat { name: "blk.0.attn_q.weight".into(), rows: 8, cols: 256, ty: F32, a: vec![0.1; 512], b: vec![0.1; 16] }] };
    let wide = f.path("wide.gguf");
    write_adapter(&ad, "qwen2", &wide);
    let (iq2, xs) = (f.path("iq2.gguf"), f.path("xs.gguf"));
    one(IQ2_XXS, 66, &iq2);
    one(IQ4_XS, 136, &xs);
    assert_eq!(refused(&spec(&iq2, &[(&wide, 1.0)], &out, Target::Same)), "err_lora_join_needs_imatrix");
    assert_eq!(refused(&spec(&xs, &[(&wide, 1.0)], &out, Target::Same)), "err_lora_join_type");
    for b in [&iq2, &xs] {
        assert_eq!(join::plan(&spec(b, &[(&wide, 1.0)], &out, Target::Q8)).unwrap().types, ["Q8_0"]);
    }
    assert!(!out.exists());
}

/// With real files (not run by default): how far the joined file is from the base with the adapter attached, with the base alone as the
/// yardstick (the size of what the adapter does). `BURITI_TEST_MODEL` = the base, `BURITI_TEST_LORA` = the adapter,
/// `BURITI_TEST_LORA_SCALE` (1), `BURITI_TEST_JOIN_TYPE` (same, Q8_0, F16), `BURITI_TEST_IMATRIX` (a matrix file), `BURITI_TEST_TEXT`, and
/// `BURITI_TEST_OUT` = a folder with room for the joined file (deleted at the end). One model is in memory at a time.
#[test]
#[ignore]
fn a70_real_joined_file_against_the_base_with_its_adapter() {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(base), Some(ad), Some(dir)) = (env("BURITI_TEST_MODEL"), env("BURITI_TEST_LORA"), env("BURITI_TEST_OUT")) else {
        eprintln!("skipped: set BURITI_TEST_MODEL, BURITI_TEST_LORA and BURITI_TEST_OUT");
        return;
    };
    let (base, ad) = (std::path::PathBuf::from(base), std::path::PathBuf::from(ad));
    let scale: f32 = env("BURITI_TEST_LORA_SCALE").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let target = Target::parse(&env("BURITI_TEST_JOIN_TYPE").unwrap_or_default()).unwrap();
    let text = env("BURITI_TEST_TEXT").unwrap_or_else(|| "The capital of Brazil is Brasilia, and its largest city is Sao Paulo. The capital of France is".into());
    let out = Path::new(&dir).join(format!("a70-joined-{}.gguf", std::process::id()));
    let mut s = spec(&base, &[(&ad, scale)], &out, target);
    s.threads = 0;
    if let Some(p) = env("BURITI_TEST_IMATRIX") {
        s.imatrix_name = Path::new(&p).file_name().unwrap().to_string_lossy().into_owned();
        s.imatrix = Some(p.into());
    }
    let r = go(&s);
    eprintln!("JOIN {r:?}");
    // log-probabilities of every position of the text
    let run = |path: &Path, with: bool| -> Vec<Vec<f32>> {
        let mut m = Model::load(path).unwrap();
        if with {
            assert!(m.attach_lora(&[(ad.clone(), scale)]).is_empty());
        }
        let mut ids = m.tok.encode_plain(&text);
        if let Some(b) = m.tok.bos() {
            ids.insert(0, b);
        }
        logits_each(&m, &ids[..ids.len().min(128)])
            .into_iter()
            .map(|l| {
                let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = max + l.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
                l.iter().map(|x| x - lse).collect()
            })
            .collect()
    };
    let (attached, joined, alone) = (run(&base, true), run(&out, false), run(&base, false));
    std::fs::remove_file(&out).unwrap();
    // the ten likeliest tokens of the base with the adapter, and the divergence (KL) of the whole distribution
    let compare = |name: &str, other: &[Vec<f32>]| -> f64 {
        let (mut sum, mut n, mut same, mut kl, mut worst) = (0f64, 0usize, 0usize, 0f64, 0f32);
        for (a, b) in attached.iter().zip(other) {
            let mut idx: Vec<usize> = (0..a.len()).collect();
            idx.sort_by(|x, y| a[*y].total_cmp(&a[*x]));
            let best = |v: &[f32]| (0..v.len()).fold(0, |m, i| if v[i] > v[m] { i } else { m });
            same += (best(a) == best(b)) as usize;
            for &t in &idx[..10] {
                sum += (a[t] - b[t]).abs() as f64;
                worst = worst.max((a[t] - b[t]).abs());
                n += 1;
            }
            kl += a.iter().zip(b).map(|(x, y)| (*x as f64).exp() * (*x as f64 - *y as f64)).sum::<f64>();
        }
        let pos = attached.len();
        eprintln!("{name}: top-10 log-probability differs by {:.4} on average (at most {worst:.4}), same first choice in {same} of {pos}, KL {:.5}", sum / n as f64, kl / pos as f64);
        kl / pos as f64
    };
    let (kj, kb) = (compare("JOINED vs base+adapter", &joined), compare("BASE ALONE vs base+adapter", &alone));
    eprintln!("the joined file is at {:.1}% of the distance of the base alone", kj / kb.max(1e-12) * 100.0);
    assert!(kj < kb, "the joined file is no closer to the adapter than the base alone ({kj} and {kb})");
}
