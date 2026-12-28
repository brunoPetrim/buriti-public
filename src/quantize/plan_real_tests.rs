//! Real-file measurement of the plan by measured error (ROADMAP-PERFORMANCE P16): at the SAME size as the usual mix, is the planned file
//! closer to the float model? Everything runs in the own engine; the distance is the mean KL(float || quantized) over every position of a
//! text that is not part of the calibration text.
//!
//! `BURITI_QUANT_SRC=<f16.gguf> BURITI_P16_DIR=<work folder> [BURITI_P16_TYPES=Q4_K_M,Q3_K_M] cargo test p16_plan_real -- --ignored --nocapture`
//! The matrix (`p16.imatrix.gguf`) is made in the folder when it is not there. One `P16` line per file; the quantized files are deleted.

use std::{
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};

use super::{
    errplan::{plan_by_error, Aim, Request},
    *,
};
use crate::native::model::Model;

/// Prose in two languages, code and arithmetic: short, written for this test, not in `imatrix/calib.txt`.
const TEXT: &str = "The lighthouse keeper wrote the weather in a small notebook every evening. In winter the wind came from the north and the boats \
stayed in the harbour; in summer he counted the sails and guessed which of them would come back before dark. When the lamp was replaced by an \
electric one, nobody asked him to stop, so he went on writing for eleven more years.\n\n\
O mercado abre antes do sol nascer. Os feirantes descarregam caixas de manga, caju e maracuja, e o cheiro do cafe passado na hora chega ate a \
praca. Quem compra cedo escolhe melhor, quem chega tarde paga menos. A cidade inteira cabe naquela rua por algumas horas.\n\n\
def median(values):\n    ordered = sorted(values)\n    middle = len(ordered) // 2\n    if len(ordered) % 2 == 1:\n        return ordered[middle]\n    \
return (ordered[middle - 1] + ordered[middle]) / 2\n\n\
A train leaves at 9:40 and arrives at 12:15, so the trip takes 2 hours and 35 minutes. If a ticket costs 18 dollars, three tickets cost 54 dollars.";

/// The log-probabilities after each token of the text, one vector per position.
fn log_probs(path: &Path) -> Vec<Vec<f32>> {
    let m = Model::load(path).expect("load the model");
    let mut ids = m.tok.encode_plain(TEXT);
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    let mut s = m.new_session(ids.len() + 8);
    let mut out = Vec::with_capacity(ids.len());
    for (i, id) in ids.iter().enumerate() {
        m.forward_batch(&mut s, &[*id], i, true);
        let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + (s.logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln()) as f32;
        out.push(s.logits.iter().map(|l| l - lse).collect());
    }
    out
}

/// Mean KL and how many positions keep the same first choice.
fn distance(reference: &[Vec<f32>], other: &[Vec<f32>]) -> (f64, f64) {
    let best = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
    let (mut kl, mut same) = (0f64, 0usize);
    for (r, o) in reference.iter().zip(other) {
        kl += r.iter().zip(o).map(|(a, b)| (*a as f64).exp() * (*a as f64 - *b as f64)).sum::<f64>();
        same += (best(r) == best(o)) as usize;
    }
    (kl / reference.len() as f64, 100.0 * same as f64 / reference.len() as f64)
}

/// Total bytes of the tensors named in `names` inside a file.
fn bytes_of(path: &Path, names: &[String]) -> (u64, u64) {
    let src = Source::open(path).unwrap();
    let (mut b, mut w) = (0u64, 0u64);
    for t in &src.hdr.tensors {
        if names.contains(&t.name) {
            let Some(Fmt::Dt(d)) = Fmt::from_id(t.ty) else { panic!("{}: format {}", t.name, t.ty) };
            let n = nelements(&t.dims).unwrap();
            b += kernels::row_size(d, t.dims[0] as usize) as u64 * (n / t.dims[0]);
            w += n;
        }
    }
    (b, w)
}

#[test]
#[ignore]
fn p16_plan_real() {
    let srcp = PathBuf::from(std::env::var("BURITI_QUANT_SRC").expect("set BURITI_QUANT_SRC"));
    let dir = PathBuf::from(std::env::var("BURITI_P16_DIR").expect("set BURITI_P16_DIR"));
    let types = std::env::var("BURITI_P16_TYPES").unwrap_or_else(|_| "Q4_K_M,Q3_K_M".into());
    let imp = dir.join("p16.imatrix.gguf");
    if !imp.exists() {
        let spec = crate::imatrix::run::Spec { model_path: srcp.clone(), text_path: None, chunks: 12, ctx: 256, out_path: imp.clone(), model_name: "p16".into(), threads: 0 };
        crate::imatrix::run::run(&spec, &AtomicBool::new(false), &mut |_| {}).expect("the matrix");
    }
    let im = Arc::new(imatrix::read(&imp).expect("read the matrix"));
    let reference = log_probs(&srcp);
    println!("P16 positions={}", reference.len());
    let make = |q: QType, overrides: Vec<Override>, with: bool| -> PathBuf {
        let out = dir.join("p16-out.gguf");
        let _ = std::fs::remove_file(&out);
        run(&srcp, &out, q, &Options { overrides, imatrix: with.then(|| im.clone()), ..Default::default() }).expect("quantize");
        out
    };
    let measure = |label: String, out: PathBuf| {
        let (kl, same) = distance(&reference, &log_probs(&out));
        println!("P16 {label}: bytes={} KL={kl:.5} same_first={same:.1}%", std::fs::metadata(&out).unwrap().len());
        let _ = std::fs::remove_file(&out);
    };
    let only_page = std::env::var("BURITI_P16_PAGE").is_ok();
    for t in types.split(',') {
        let q = QType::parse(t.trim()).unwrap();
        // what the page asks for: the word table and the output keep the type of the mix, the size of the rest is the one of the mix
        let probe = plan_by_error(&srcp, &Request::for_page(8.0, true), Some(&im), &AtomicBool::new(false)).unwrap();
        let names: Vec<String> = probe.choices.iter().map(|c| c.name.clone()).collect();
        let plain = make(q, Vec::new(), true);
        let (b, w) = bytes_of(&plain, &names);
        let bpw = b as f64 * 8.0 / w as f64;
        measure(format!("{t} usual mix, with the matrix"), plain);
        for (set, cands) in [("K only", vec![Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::Q8_0]), ("K and IQ", errplan::default_candidates(true))] {
            let req = Request { candidates: cands, sample_rows: 64, ..Request::for_page(bpw, true) };
            let p = plan_by_error(&srcp, &req, Some(&im), &AtomicBool::new(false)).unwrap();
            measure(format!("{t} plan of the page, {set} ({:.3} bits without the output)", p.achieved_bpw), make(q, p.overrides, true));
        }
        if only_page {
            continue;
        }
        // the size the plan may use: what the usual mix spends on the tensors the plan covers
        let plain = make(q, Vec::new(), true);
        let probe = plan_by_error(&srcp, &Request::new(8.0, true), Some(&im), &AtomicBool::new(false)).unwrap();
        let names: Vec<String> = probe.choices.iter().map(|c| c.name.clone()).collect();
        let (b, w) = bytes_of(&plain, &names);
        let bpw = b as f64 * 8.0 / w as f64;
        measure(format!("{t} usual mix, with the matrix ({bpw:.3} bits)"), plain);
        measure(format!("{t} usual mix, no matrix"), make(q, Vec::new(), false));
        for (name, aim) in [("absolute", Aim::Absolute), ("relative", Aim::Relative)] {
            for (set, cands) in [("K only", vec![Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::Q8_0]), ("K and IQ", errplan::default_candidates(true))] {
                let req = Request { target_bpw: bpw, candidates: cands, sample_rows: 64, aim, keep_output: false };
                let p = plan_by_error(&srcp, &req, Some(&im), &AtomicBool::new(false)).unwrap();
                let mut spread: std::collections::BTreeMap<&str, usize> = Default::default();
                for c in &p.choices {
                    *spread.entry(Dtype::NAMES[c.to as usize]).or_default() += 1;
                }
                measure(format!("{t} plan {name}, {set} ({:.3} bits) {spread:?}", p.achieved_bpw), make(q, p.overrides, true));
            }
        }
    }
}
