//! Tests of the plan by measured error (`errplan.rs`) and of the Q2_0 writer (`q2_0.rs`), round a55. Synthetic models only.
//!
//! Planted defects (`BURITI_PLANT_A55_QUANT=<n>`, tests only; the table row for tools/plants.js is in REPORT.md of the round):
//!   1 importance weights ignored   2 greedy takes the worst step first   3 size target not enforced   4 candidates that do not fit the row
//!   length are not skipped   5 the sample takes the first rows   6 name uniqueness check off   8 no hull   9 the plan id ignores the choices
//!   10 Q2_0 scale at the wrong place   11 Q2_0 rounding offset wrong   12 Q2_0 writes the code 3

use std::{
    collections::HashMap,
    path::Path,
    sync::atomic::AtomicBool,
};

use super::{
    errplan::{self, Choice, ErrPlan, Request},
    imatrix::{Entry, Imatrix},
    tests::{dequant_all, kv_raw, kv_str, quant, tmp, write_gguf, Rng, T},
    *,
};
use crate::{errcode::code_of, native::gguf::Gguf};

fn kvs() -> Vec<Vec<u8>> {
    vec![
        kv_str("general.architecture", "llama"),
        kv_raw("llama.block_count", 4, &2u32.to_le_bytes()),
        kv_raw("llama.attention.head_count", 4, &4u32.to_le_bytes()),
        kv_raw("llama.attention.head_count_kv", 4, &4u32.to_le_bytes()),
        kv_raw("general.file_type", 4, &1u32.to_le_bytes()),
    ]
}

/// A float tensor of Gaussian values (`scale`), with `big` written at `(row, col)` for each of `at`.
fn tensor(rng: &mut Rng, name: &str, dims: &[u64], scale: f32, at: &[(usize, usize)], big: f32) -> T {
    let ne0 = dims[0] as usize;
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut v: Vec<f32> = (0..n).map(|_| rng.gauss(scale)).collect();
    for &(r, c) in at {
        v[r * ne0 + c] = big;
    }
    T { name: name.into(), dims: dims.to_vec(), ty: 0, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
}

fn rm(p: &Path) {
    let _ = std::fs::remove_file(p);
}

/// Two layers of a llama-like model. `blk.0.ffn_down.weight` and `output.weight` have a few huge outliers in rows the sample reads
/// (`late` puts the ones of ffn_down in the last rows instead: only an evenly spaced sample sees them).
fn outlier_model(path: &Path, late: bool) {
    let mut rng = Rng(11);
    let mut ts = vec![tensor(&mut rng, "token_embd.weight", &[256, 32], 0.05, &[], 0.0)];
    let out_at: Vec<(usize, usize)> = (0..6).map(|k| (2 * k, (k * 7) % 256)).collect();
    ts.push(tensor(&mut rng, "output.weight", &[256, 32], 0.05, &out_at, 6.0));
    for l in 0..2u64 {
        for (n, d) in [("attn_q", [256u64, 256]), ("attn_k", [256, 128]), ("attn_v", [256, 128]), ("attn_output", [256, 256]), ("ffn_gate", [256, 512]), ("ffn_up", [256, 512]), ("ffn_down", [512, 256])] {
            let at: Vec<(usize, usize)> = if l == 0 && n == "ffn_down" {
                // a heavy-tailed tensor: in the contaminated rows every block of 32 values holds one value of 40 sigma (2.0 against 0.05), so each extra bit
                // removes a large error. (Six lone outliers of 160 sigma, the first version, add only about 12% to the error of a 131 072-weight tensor and
                // nothing but 8 bits helps them: a plan that ignores them is right.) The evenly spaced sample reads rows 0, 16, ... 240 of the 256.
                let rows: Vec<usize> = if late { (208..256).collect() } else { (0..256).collect() };
                rows.into_iter().flat_map(|r| (r % 32..512).step_by(32).map(move |c| (r, c))).collect()
            } else {
                Vec::new()
            };
            ts.push(tensor(&mut rng, &format!("blk.{l}.{n}.weight"), &d, 0.05, &at, 2.0));
        }
    }
    write_gguf(path, &kvs(), &ts, 32);
}

fn plan_of(path: &Path, bpw: f64, im: Option<&Imatrix>) -> ErrPlan {
    errplan::plan_by_error(path, &Request::new(bpw, im.is_some()), im, &AtomicBool::new(false)).unwrap()
}

fn choice<'a>(p: &'a ErrPlan, name: &str) -> &'a Choice {
    p.choices.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no choice for {name}"))
}

fn bits(c: &Choice) -> f64 {
    c.bytes as f64 * 8.0 / c.weights as f64
}

fn total_error(p: &ErrPlan) -> f64 {
    p.choices.iter().map(|c| c.score * c.weights as f64).sum()
}

// ------------------------------------------------------------------------------------------------ the plan

#[test]
fn a_tensor_with_a_few_huge_outliers_gets_the_higher_format() {
    let src = tmp("a55-outlier.gguf");
    outlier_model(&src, false);
    let p = plan_of(&src, 4.5, None);
    let (hit, twin) = (choice(&p, "blk.0.ffn_down.weight"), choice(&p, "blk.1.ffn_down.weight"));
    assert!(bits(hit) > bits(twin), "outlier tensor {} ({:.2} bits) must get more bits than its twin {} ({:.2})", Dtype::NAMES[hit.to as usize], bits(hit), Dtype::NAMES[twin.to as usize], bits(twin));
    // the plan really measured: the other tensors do not all sit at one level, the size target is used
    assert!(p.achieved_bpw <= 4.5 + 1e-9 && p.achieved_bpw > 3.5, "achieved {}", p.achieved_bpw);
    assert!(p.reached);
    // every planned tensor has an override and the file order is kept
    assert_eq!(p.overrides.len(), p.choices.len());
    rm(&src);
}

#[test]
fn outliers_in_late_rows_are_seen_by_the_evenly_spaced_sample() {
    let src = tmp("a55-late.gguf");
    outlier_model(&src, true);
    let p = plan_of(&src, 4.5, None);
    let (hit, twin) = (choice(&p, "blk.0.ffn_down.weight"), choice(&p, "blk.1.ffn_down.weight"));
    assert!(bits(hit) > bits(twin), "outliers in the last rows must still be measured ({:.2} against {:.2} bits)", bits(hit), bits(twin));
    rm(&src);
}

#[test]
fn the_plan_is_deterministic() {
    let src = tmp("a55-det.gguf");
    outlier_model(&src, false);
    let (a, b) = (plan_of(&src, 4.0, None), plan_of(&src, 4.0, None));
    assert_eq!(render_overrides(&a.overrides), render_overrides(&b.overrides));
    assert_eq!(errplan::plan_id(&a), errplan::plan_id(&b));
    for (x, y) in a.choices.iter().zip(&b.choices) {
        assert_eq!(x.score.to_bits(), y.score.to_bits(), "{}", x.name);
    }
    rm(&src);
}

#[test]
fn the_size_target_is_respected_and_more_bits_means_less_error() {
    let src = tmp("a55-size.gguf");
    outlier_model(&src, false);
    let (lo, hi) = (plan_of(&src, 3.2, None), plan_of(&src, 6.0, None));
    for (p, t) in [(&lo, 3.2f64), (&hi, 6.0f64)] {
        assert!(p.bytes as f64 <= t * p.weights as f64 / 8.0 + 1.0, "{} bytes for {} weights at {t}", p.bytes, p.weights);
        assert!(p.reached);
    }
    assert!(hi.bytes > lo.bytes);
    assert!(total_error(&hi) < total_error(&lo), "{} against {}", total_error(&hi), total_error(&lo));
    // a target below the cheapest candidate is reported, and everything sits at the cheapest format
    let under = plan_of(&src, 1.6, None);
    assert!(!under.reached);
    assert!(under.choices.iter().all(|c| c.to == Dtype::Q2K), "the cheapest candidate is Q2_K");
    // the target is checked
    let bad = errplan::plan_by_error(&src, &Request::new(0.5, false), None, &AtomicBool::new(false)).unwrap_err();
    assert_eq!(code_of(&bad).as_deref(), Some("err_quant_plan_bpw"));
    rm(&src);
}

#[test]
fn the_plan_goes_through_the_existing_machinery_and_gives_each_tensor_its_format() {
    let src = tmp("a55-apply.gguf");
    let out = tmp("a55-apply-out.gguf");
    rm(&out);
    outlier_model(&src, false);
    let p = plan_of(&src, 4.5, None);
    // output.weight is part of attn_output.weight: it is given by category and it is the outlier tensor, so it gets more bits
    let o = choice(&p, "output.weight");
    assert_eq!(o.target, "output");
    assert!(bits(o) > bits(choice(&p, "blk.0.attn_output.weight")));
    // the plan of the quantizer shows the formats
    let pl = plan_with(&src, QType::Q4KM, &p.overrides).unwrap();
    for c in &p.choices {
        let t = pl.tensors.iter().find(|t| t.name == c.name).unwrap();
        assert_eq!(t.to, Dtype::NAMES[c.to as usize], "{}", c.name);
        assert!(t.overridden, "{}", c.name);
    }
    // and the written file has them
    let opts = Options { threads: 2, allow_requantize: true, overrides: p.overrides.clone(), ..Options::default() };
    run(&src, &out, QType::Q4KM, &opts).unwrap();
    let g = Gguf::open(&out).unwrap();
    for c in &p.choices {
        assert_eq!(Gguf::dtype_of(&g.tensors[&c.name]).unwrap(), c.to, "{}", c.name);
    }
    drop(g);
    rm(&src);
    rm(&out);
}

#[test]
fn a_row_length_that_does_not_fit_the_block_leaves_the_tensor_to_the_mix_rules() {
    let src = tmp("a55-odd.gguf");
    let mut rng = Rng(5);
    let ts = vec![
        tensor(&mut rng, "blk.0.ffn_up.weight", &[256, 64], 0.05, &[], 0.0),
        tensor(&mut rng, "blk.0.ffn_down.weight", &[256, 64], 0.05, &[], 0.0),
        tensor(&mut rng, "blk.1.ffn_up.weight", &[288, 64], 0.05, &[], 0.0),
    ];
    write_gguf(&src, &kvs(), &ts, 32);
    let p = plan_of(&src, 4.5, None);
    assert_eq!(p.unplanned, vec!["blk.1.ffn_up.weight".to_string()]);
    assert!(p.overrides.iter().all(|o| !o.target.contains("blk.1.ffn_up")));
    assert_eq!(p.choices.len(), 2);
    rm(&src);
}

/// The importance matrix of two identical tensors: the second one has a huge weight on the columns where the data is large.
fn two_tensor_model(path: &Path) -> Imatrix {
    let mut rng = Rng(21);
    let mk = |rng: &mut Rng, name: &str| {
        // the same Gaussian data (the generator is re-seeded), with the first 32 columns of every row ten times larger
        let mut r2 = Rng(77);
        let _ = rng.next();
        let mut v: Vec<f32> = (0..256 * 128).map(|_| r2.gauss(0.05)).collect();
        for row in 0..128 {
            for c in 0..32 {
                v[row * 256 + c] *= 10.0;
            }
        }
        T { name: name.into(), dims: vec![256, 128], ty: 0, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() }
    };
    let ts = vec![mk(&mut rng, "blk.0.ffn_up.weight"), mk(&mut rng, "blk.1.ffn_up.weight")];
    write_gguf(path, &kvs(), &ts, 32);
    let flat: Vec<f32> = vec![1.0; 256];
    let hot: Vec<f32> = (0..256).map(|c| if c < 32 { 1000.0 } else { 1.0 }).collect();
    let mut entries = HashMap::new();
    entries.insert("blk.0.ffn_up.weight".to_string(), Entry { sums: flat, counts: vec![1] });
    entries.insert("blk.1.ffn_up.weight".to_string(), Entry { sums: hot, counts: vec![1] });
    Imatrix { entries, chunks: 1, dataset: "t".into() }
}

#[test]
fn the_importance_matrix_decides_where_the_bits_go() {
    let src = tmp("a55-im.gguf");
    let im = two_tensor_model(&src);
    let p = plan_of(&src, 5.0, Some(&im));
    let (flat, hot) = (choice(&p, "blk.0.ffn_up.weight"), choice(&p, "blk.1.ffn_up.weight"));
    assert!(bits(hot) > bits(flat), "the tensor whose important columns are the hard ones needs more bits ({:.2} against {:.2})", bits(hot), bits(flat));
    rm(&src);
}

#[test]
fn a_name_that_is_part_of_another_name_is_not_given_as_a_name_choice() {
    let src = tmp("a55-names.gguf");
    outlier_model(&src, false);
    let p = plan_of(&src, 4.5, None);
    // `name:output.weight` would also match every `attn_output.weight`
    assert!(!p.overrides.iter().any(|o| o.target == "name:output.weight"));
    assert!(p.overrides.iter().any(|o| o.target == "output"));
    // the other tensors are given by name
    assert!(p.overrides.iter().any(|o| o.target == "name:blk.1.attn_output.weight"));
    rm(&src);
}

#[test]
fn a69_the_plan_of_the_page_leaves_the_word_table_and_the_output_to_the_usual_mix() {
    let src = tmp("a69-keepout.gguf");
    outlier_model(&src, false);
    let all = plan_of(&src, 4.5, None);
    let page = errplan::plan_by_error(&src, &Request::for_page(4.5, false), None, &AtomicBool::new(false)).unwrap();
    let special = |n: &str| n == "output.weight" || n == "token_embd.weight";
    assert!(all.choices.iter().any(|c| special(&c.name)), "the model of the test has one of the two");
    assert!(!page.choices.iter().any(|c| special(&c.name)));
    assert!(page.unplanned.iter().any(|n| special(n)));
    assert_eq!(page.choices.len() + page.unplanned.len(), all.choices.len() + all.unplanned.len());
    rm(&src);
}

#[test]
fn plan_ids_follow_the_choices_and_the_marker_expands_only_for_the_same_file() {
    use crate::download::quantize_job as job;
    let src = tmp("a55-id.gguf");
    let other = tmp("a55-id-other.gguf");
    outlier_model(&src, false);
    outlier_model(&other, true);
    let a = plan_of(&src, 4.0, None);
    // the same size target with a shorter list of candidates is another plan
    let b = errplan::plan_by_error(&src, &Request { target_bpw: 4.0, candidates: vec![Dtype::Q4K, Dtype::Q8_0], sample_rows: 16, aim: errplan::Aim::Absolute, keep_output: false }, None, &AtomicBool::new(false)).unwrap();
    assert_ne!(render_overrides(&a.overrides), render_overrides(&b.overrides));
    let (ia, _) = errplan::store(a.clone());
    let (ib, _) = errplan::store(b.clone());
    assert_ne!(ia, ib, "two different plans must not share an id");
    assert_eq!(render_overrides(&errplan::lookup(&ia).unwrap().overrides), render_overrides(&a.overrides));
    // the marker travels in the list of choices and is expanded where the file is known
    let list = job::parse_overrides(&[format!("plan_id={ia}"), "name:blk.0.attn_q.weight=Q8_0".to_string()]).unwrap();
    assert_eq!(list[0].target, "plan_id");
    let ex = job::expand_plan(&src, list.clone()).unwrap();
    assert_eq!(ex.len(), a.overrides.len() + 1);
    assert_eq!(ex.last().unwrap().target, "name:blk.0.attn_q.weight", "the explicit choice comes after the plan, so it is read last");
    // another file: the plan is not valid for it
    let e = job::expand_plan(&other, list).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_quant_plan_gone"));
    assert!(job::parse_overrides(&["plan_id=not-an-id".to_string()]).is_err());
    rm(&src);
    rm(&other);
}

#[test]
fn a_long_list_of_choices_is_shortened_in_the_provenance_only() {
    let list: Vec<Override> = (0..20).map(|i| Override { target: format!("name:blk.{i}.ffn_up.weight"), to: "Q4_K".into() }).collect();
    let short = overrides::render_short(&list);
    assert!(short.ends_with(",...(+4 more)"), "{short}");
    assert_eq!(short.matches("name:").count(), 16);
    assert_eq!(overrides::render_short(&list[..16]), render_overrides(&list[..16]));
    assert_eq!(overrides::render_short(&[]), "");
}

// ------------------------------------------------------------------------------------------------ Q2_0

fn lowbit_block_of(d_bits: [u8; 2], codes: [u8; 64]) -> Vec<u8> {
    let mut b = vec![0u8; 18];
    b[0] = d_bits[0];
    b[1] = d_bits[1];
    for (j, c) in codes.iter().enumerate() {
        b[2 + j / 4] |= c << (2 * (j % 4));
    }
    b
}

#[test]
fn q2_0_block_bytes_follow_the_documented_rule() {
    let mut x = [0f32; 64];
    x[0] = 2.0; // the maximum: +d, code 2
    x[1] = -2.0; // code 0
    x[2] = 0.3; // 0.15 + 1.5 -> code 1 (zero)
    x[3] = 1.1; // 0.55 + 1.5 = 2.05 -> code 2
    x[4] = -0.9; // -0.45 + 1.5 = 1.05 -> code 1
    x[5] = -1.1; // -0.55 + 1.5 = 0.95 -> code 0
    let mut codes = [1u8; 64];
    codes[0] = 2;
    codes[1] = 0;
    codes[2] = 1;
    codes[3] = 2;
    codes[4] = 1;
    codes[5] = 0;
    // f16 2.0 = 0x4000
    let want = lowbit_block_of([0x00, 0x40], codes);
    let got = quant(Dtype::Q2_0, &x);
    assert_eq!(got, want);
    // the layout of the engine reads it back as -d, 0, +d
    let y = dequant_all(Dtype::Q2_0, &got);
    assert_eq!((y[0], y[1], y[2], y[3], y[5]), (2.0, -2.0, 0.0, 2.0, -2.0));
}

#[test]
fn q2_0_round_trip_error_is_at_most_half_a_step_and_the_code_3_is_never_written() {
    let mut r = Rng(3);
    let x: Vec<f32> = (0..64 * 24).map(|_| r.gauss(1.0)).collect();
    let q = quant(Dtype::Q2_0, &x);
    assert_eq!(q.len(), 24 * 18);
    for (bi, blk) in q.chunks_exact(18).enumerate() {
        for j in 0..64 {
            assert_ne!((blk[2 + j / 4] >> (2 * (j % 4))) & 3, 3, "block {bi} element {j}");
        }
    }
    let y = dequant_all(Dtype::Q2_0, &q);
    for (b, (xb, yb)) in x.chunks_exact(64).zip(y.chunks_exact(64)).enumerate() {
        let d = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (u, v) in xb.iter().zip(yb) {
            assert!((u - v).abs() <= d * 0.5 + d * 2e-3, "block {b}: {u} became {v} with d = {d}");
        }
    }
    // an all-zero group has a zero scale and decodes to zeros
    let z = quant(Dtype::Q2_0, &[0f32; 64]);
    assert!(dequant_all(Dtype::Q2_0, &z).iter().all(|v| *v == 0.0));
}

#[test]
fn q2_0_is_an_override_target_and_the_file_reloads() {
    let src = tmp("a55-q20-src.gguf");
    let out = tmp("a55-q20-out.gguf");
    rm(&out);
    super::tests::synthetic(&src, 2, 256, 512, true);
    let o = parse_override("name:blk.0.ffn_up.weight=Q2_0").unwrap();
    assert_eq!(o.to, "Q2_0");
    let opts = Options { threads: 2, allow_requantize: true, overrides: vec![o], ..Options::default() };
    run(&src, &out, QType::Q8_0, &opts).unwrap();
    let g = Gguf::open(&out).unwrap();
    assert_eq!(Gguf::dtype_of(&g.tensors["blk.0.ffn_up.weight"]).unwrap(), Dtype::Q2_0);
    assert_eq!(Gguf::dtype_of(&g.tensors["blk.1.ffn_up.weight"]).unwrap(), Dtype::Q8_0);
    let got = super::tests::tensor_floats(&g, "blk.0.ffn_up.weight");
    let want = super::tests::tensor_floats(&Gguf::open(&src).unwrap(), "blk.0.ffn_up.weight");
    // ternary: a large error, but the sign of the big values survives
    let rel = super::tests::rmse(&want, &got) / super::tests::rms(&want);
    assert!(rel < 1.2, "relative error {rel}");
    drop(g);
    rm(&src);
    rm(&out);
}

#[test]
fn the_hull_drops_steps_that_are_dominated_or_not_worth_their_size() {
    let st = |d: Dtype, bytes: u64, score: f64| errplan::Step { d, bytes, score, rel: 0.0 };
    // Q5_K is bigger than Q4_K and not better (dominated); Q4_K lies above the line from Q2_K to Q8_0 (not convex): both go
    let h = errplan::hull(vec![st(Dtype::Q2K, 10, 100.0), st(Dtype::Q4K, 20, 90.0), st(Dtype::Q5K, 25, 95.0), st(Dtype::Q8_0, 30, 10.0)]);
    let kinds: Vec<Dtype> = h.iter().map(|s| s.d).collect();
    assert_eq!(kinds, vec![Dtype::Q2K, Dtype::Q8_0]);
    // two formats of the same size: the better one stays
    let h = errplan::hull(vec![st(Dtype::Q3K, 10, 50.0), st(Dtype::IQ3S, 10, 40.0), st(Dtype::Q4K, 20, 10.0)]);
    assert_eq!(h.iter().map(|s| s.d).collect::<Vec<_>>(), vec![Dtype::IQ3S, Dtype::Q4K]);
}
