//! Tests of the calibration runner (A33-IMATRIX): the blocks, the BOS rule, the text file checks, and whole runs on the synthetic mini models of
//! `tools/fixtures/synth/` (the real loader and kernels; the matrix is written by the quantizer's own writer and read back).
//! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
//!    7 only the first block starts with BOS               -> plan_chunks_cuts_exact_blocks_and_puts_bos_first
//!    8 the last block is lost                             -> plan_chunks_cuts_exact_blocks_and_puts_bos_first, a_full_run_writes_the_matrix_and_the_record
//!    9 the output matrix is never recorded                -> (collect_tests) a_batch_and_token_by_token_record_the_same, a_full_run_writes_the_matrix_and_the_record
//!   21 a cancel is ignored                                -> a_cancel_stops_the_run_and_writes_nothing
//!   22 the support check is skipped                       -> models_the_engine_cannot_hook_are_refused_with_a_coded_error
//!   24 a block continues the cache of the one before it   -> blocks_are_independent_of_each_other
//!
//! Not covered: a real model, the text file larger than 64 MB, the time a run takes.

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use super::{
    collect,
    run::{self, plan_chunks, RunEnd, Spec, Update},
    tests::{paths_in, scratch},
    *,
};
use crate::native::model::Model;

fn fixture(arch: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"))
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

fn spec(out: &Path, chunks: u32, ctx: u32) -> Spec {
    Spec { model_path: fixture("llama"), text_path: None, chunks, ctx, out_path: out.to_path_buf(), model_name: "llama.gguf".into(), threads: 0 }
}

#[test]
fn plan_chunks_cuts_exact_blocks_and_puts_bos_first() {
    let toks: Vec<u32> = (0..100).collect();
    let b = plan_chunks(&toks, 10, 5, Some(999));
    assert_eq!(b.len(), 5);
    for (i, blk) in b.iter().enumerate() {
        assert_eq!(blk.len(), 10);
        assert_eq!(blk[0], 999, "block {i} starts with BOS");
        assert_eq!(&blk[1..], &toks[i * 10 + 1..(i + 1) * 10], "the rest of block {i} is the text");
    }
    // a model without BOS: the text as it is
    let b = plan_chunks(&toks, 10, 3, None);
    assert_eq!(b, vec![toks[0..10].to_vec(), toks[10..20].to_vec(), toks[20..30].to_vec()]);
    // fewer tokens than asked for: only whole blocks, the tail is dropped
    let b = plan_chunks(&toks[..95], 10, 40, None);
    assert_eq!(b.len(), 9);
    assert_eq!(b[8], toks[80..90].to_vec());
    // not even one block
    assert!(plan_chunks(&toks[..9], 10, 40, Some(1)).is_empty());
    assert!(plan_chunks(&toks, 0, 40, None).is_empty());
}

#[test]
fn the_text_file_checks() {
    let home = scratch("text");
    let (t, label) = run::read_text(None).unwrap();
    assert_eq!(t, CALIB_TEXT.replace("\r\n", "\n"));
    assert_eq!(label, "Buriti calibration text");
    std::fs::write(home.join("good.txt"), "Some plain text.\n").unwrap();
    std::fs::write(home.join("UPPER.TXT"), "More text.").unwrap();
    std::fs::write(home.join("empty.txt"), "  \n\n").unwrap();
    std::fs::write(home.join("notes.md"), "text").unwrap();
    std::fs::create_dir_all(home.join("folder.txt")).unwrap();
    let (t, label) = run::read_text(Some(&home.join("good.txt"))).unwrap();
    assert_eq!((t.as_str(), label.as_str()), ("Some plain text.\n", "good.txt"));
    assert!(run::read_text(Some(&home.join("UPPER.TXT"))).is_ok(), "the extension is not case sensitive");
    for bad in [Path::new("relative.txt").to_path_buf(), home.join("notes.md"), home.join("missing.txt"), home.join("folder.txt"), home.join("empty.txt")] {
        let e = run::read_text(Some(&bad)).expect_err(&bad.display().to_string());
        assert_eq!(code(&e), "err_imatrix_text", "{}: {e}", bad.display());
    }
    // the check alone does not read the file (the route calls it before the job)
    assert!(run::check_text_path(&home.join("empty.txt")).is_ok());
    assert!(run::check_text_path(&home.join("notes.md")).is_err());
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn tokenize_uses_only_the_bytes_asked_for_and_never_splits_a_character() {
    let _g = serial();
    let m = Model::load(&fixture("llama")).unwrap();
    let all = run::tokenize(&m, CALIB_TEXT, usize::MAX);
    let some = run::tokenize(&m, CALIB_TEXT, 100);
    assert!(some.len() <= 101, "{}: a token is at least one byte, plus the BOS", some.len());
    assert!(all.len() > some.len() * 10);
    let acc = "é".repeat(50); // two bytes each
    for max in [1, 2, 3, 99] {
        let _ = run::tokenize(&m, &acc, max); // must not panic on a cut inside a character
    }
}

#[test]
fn a_full_run_writes_the_matrix_and_the_record() {
    let _g = serial();
    let home = scratch("run");
    let paths = paths_in(&home);
    let out = dir(&paths).join("llama.imatrix.gguf");
    let mut seen: Vec<Update> = Vec::new();
    let r = run::run(&spec(&out, 3, 16), &AtomicBool::new(false), &mut |u: &Update| seen.push(u.clone())).unwrap();
    assert!(matches!(r, RunEnd::Done { chunks: 3, tokens: 48, .. }), "{r:?}");
    assert!(!collect::active(), "the hook is off again");
    // progress: loading first, then a report per block with the running total, then saving
    assert_eq!(seen[0].phase, "loading");
    let blocks: Vec<(u32, u32, u64)> = seen.iter().filter(|u| u.phase == "running" && u.chunk > 0).map(|u| (u.chunk, u.chunks, u.tokens)).collect();
    assert_eq!(blocks, vec![(1, 3, 16), (2, 3, 32), (3, 3, 48)]);
    assert_eq!(seen.last().unwrap().phase, "saving");
    // the file, read back with the quantizer's reader
    assert!(out.is_file() && !dir(&paths).join("llama.imatrix.gguf.part").exists());
    let im = crate::quantize::imatrix::read(&out).unwrap();
    assert_eq!(im.entries.len(), 15, "{:?}", im.entries.keys().collect::<Vec<_>>());
    assert_eq!(im.entries["blk.0.attn_q.weight"].counts, vec![48], "3 blocks of 16 rows");
    assert_eq!(im.entries["blk.1.ffn_down.weight"].counts, vec![48]);
    let output = im.entries.get("output.weight").or_else(|| im.entries.get("token_embd.weight")).expect("the output matrix");
    assert_eq!(output.counts, vec![48]);
    // the record that the list shows
    let items = list(&paths);
    assert_eq!(items.len(), 1);
    assert_eq!((items[0].name.as_str(), items[0].model.as_str(), items[0].chunks, items[0].dataset.as_str()), ("llama.imatrix.gguf", "llama.gguf", 3, "Buriti calibration text"));
    // the same run again gives the same numbers
    let out2 = dir(&paths).join("again.imatrix.gguf");
    run::run(&spec(&out2, 3, 16), &AtomicBool::new(false), &mut |_u: &Update| {}).unwrap();
    let im2 = crate::quantize::imatrix::read(&out2).unwrap();
    for (k, e) in &im.entries {
        assert_eq!(e.counts, im2.entries[k].counts, "{k}");
        assert_eq!(e.sums.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), im2.entries[k].sums.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{k}");
    }
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn a_text_file_of_the_user_is_used_and_named() {
    let _g = serial();
    let home = scratch("usertext");
    let paths = paths_in(&home);
    let txt = home.join("mytext.txt");
    std::fs::write(&txt, "abc def. ghi jkl, mno pqr! ".repeat(200)).unwrap();
    let out = dir(&paths).join("m.imatrix.gguf");
    let mut s = spec(&out, 2, 16);
    s.text_path = Some(txt);
    let r = run::run(&s, &AtomicBool::new(false), &mut |_u: &Update| {}).unwrap();
    assert!(matches!(r, RunEnd::Done { chunks: 2, tokens: 32, .. }), "{r:?}");
    assert_eq!(list(&paths)[0].dataset, "mytext.txt");
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn a_text_too_short_for_one_block_is_refused() {
    let _g = serial();
    let home = scratch("short");
    let paths = paths_in(&home);
    let txt = home.join("tiny.txt");
    std::fs::write(&txt, "hello there").unwrap();
    let out = dir(&paths).join("t.imatrix.gguf");
    let mut s = spec(&out, 4, 64);
    s.text_path = Some(txt);
    let e = run::run(&s, &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err("too short");
    let (c, args, _) = crate::errcode::parse(&e).unwrap_or_else(|| panic!("not coded: {e}"));
    assert_eq!(c, "err_imatrix_short");
    assert_eq!(args[1], "64");
    assert!(!out.exists() && !collect::active());
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn a_cancel_stops_the_run_and_writes_nothing() {
    let _g = serial();
    let home = scratch("cancel");
    let paths = paths_in(&home);
    let out = dir(&paths).join("c.imatrix.gguf");
    // before the start
    let r = run::run(&spec(&out, 4, 16), &AtomicBool::new(true), &mut |_u: &Update| {}).unwrap();
    assert_eq!(r, RunEnd::Interrupted);
    assert!(!out.exists() && !collect::active());
    // after the first block
    let cancel = AtomicBool::new(false);
    let mut blocks_seen = 0;
    let r = run::run(&spec(&out, 4, 16), &cancel, &mut |u: &Update| {
        if u.phase == "running" && u.chunk >= 1 {
            blocks_seen += 1;
            cancel.store(true, Ordering::SeqCst);
        }
    })
    .unwrap();
    assert_eq!(r, RunEnd::Interrupted, "the run ends at the next check, not after all the blocks");
    assert_eq!(blocks_seen, 1);
    assert!(!out.exists() && !out.with_extension("gguf.part").exists() && !dir(&paths).join("c.imatrix.gguf.part").exists());
    assert!(!collect::active(), "the hook is off after a cancel");
    assert!(list(&paths).is_empty(), "no record of a run that did not finish");
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn models_the_engine_cannot_hook_are_refused_with_a_coded_error() {
    let _g = serial();
    let home = scratch("unsupported");
    let paths = paths_in(&home);
    let out = dir(&paths).join("x.imatrix.gguf");
    for arch in ["gemma4", "qwen35"] {
        let mut s = spec(&out, 2, 16);
        s.model_path = fixture(arch);
        let e = run::run(&s, &AtomicBool::new(false), &mut |_u: &Update| {}).expect_err(arch);
        assert_eq!(code(&e), "err_imatrix_engine", "{arch}: {e}");
        assert!(!out.exists() && !collect::active());
    }
    // a file that is not a model: an error, no panic
    std::fs::write(home.join("junk.gguf"), b"GGUF this is not a model").unwrap();
    let mut s = spec(&out, 2, 16);
    s.model_path = home.join("junk.gguf");
    assert!(run::run(&s, &AtomicBool::new(false), &mut |_u: &Update| {}).is_err());
    s.model_path = home.join("missing.gguf");
    assert!(run::run(&s, &AtomicBool::new(false), &mut |_u: &Update| {}).is_err());
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn blocks_are_independent_of_each_other() {
    let _g = serial();
    let m = Model::load(&fixture("llama")).unwrap();
    let a: Vec<u32> = (0..16).map(|i| 65 + (i * 7 + 3) % 40).collect();
    let b: Vec<u32> = (0..16).map(|i| 100 + (i * 5) % 30).collect();
    let record = |blocks: &[Vec<u32>]| {
        let (mm, t) = m.imatrix_source();
        let guard = collect::install(collect::Collector::for_model(mm, t)).ok().expect("free");
        assert!(run::run_blocks(&m, blocks, &AtomicBool::new(false), &mut |_u: &Update| {}).unwrap());
        guard.snapshot(blocks.len() as u32, "t")
    };
    let both = record(&[a.clone(), b.clone()]);
    let (only_a, only_b) = (record(&[a]), record(&[b]));
    assert_eq!(both.entries.len(), only_a.entries.len());
    for (k, e) in &both.entries {
        assert_eq!(e.counts[0], only_a.entries[k].counts[0] + only_b.entries[k].counts[0], "{k}");
        for (i, s) in e.sums.iter().enumerate() {
            let want = only_a.entries[k].sums[i] + only_b.entries[k].sums[i];
            assert!((s - want).abs() <= 1e-5 * want.abs() + 1e-9, "{k}[{i}]: {s} against {want}: a block must not depend on the one before it");
        }
    }
}
