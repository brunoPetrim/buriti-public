//! Loader smoke test over the synthetic mini models of `tools/gguf-synth.js` (round a24, ROADMAP item 11). The files are written by the node
//! tool and committed in `tools/fixtures/synth/` (29 to 150 KB each, byte-for-byte what the tool writes: `tools/gguf-synth.test.js` checks that and
//! checks the tool against an independent GGUF parser and against the tensor names and keys of these loaders). Here every architecture of the
//! table must LOAD with the real loader, run a prompt token by token and in one batch with identical logits (principle 1), finite logits, the same
//! result twice, and a load with the repacked layout must also run. The f64 reference of the dense-graph fixtures is in `synth_ref_tests.rs`
//! and the one of lfm2, lfm3, qwen35, deepseek2 and gpt-oss in `synth_ref2_tests.rs`; this file proves that the names, shapes,
//! keys and the vocabulary a new architecture needs are accepted end to end and that the paths agree with each other.
//!
//! Planted bugs (`BURITI_PLANT_A24_SYNTH=n`, read under `cfg(test)`): 1 the file is cut by 64 bytes (the load must refuse it: the load check);
//! 2 a NaN in the logits of the sequential run (the finite check); 3 the batch gets another token than the sequential run (the batch == sequential check).
//!
//! Not covered: a real model, tokenisation and chat template against llama.cpp, the GPU, speed, the MoE variants of qwen35 / lfm2, granitemoe.

use super::*;

#[path = "synth_ref_tests.rs"]
mod reference;
#[path = "synth_ref2_tests.rs"]
mod reference2;

/// (architecture, layers, embedding width) of the committed fixtures, written by hand from `tools/gguf-arch-table.json`.
const FIXTURES: [(&str, usize, usize); 18] = [
    ("llama", 2, 32),
    ("qwen2", 2, 32),
    ("qwen3", 2, 32),
    ("qwen3moe", 2, 32),
    ("gemma2", 2, 32),
    ("gemma3", 2, 32),
    ("gemma4", 2, 32),
    ("lfm2", 5, 32),
    ("phi3", 2, 32),
    ("olmoe", 2, 32),
    ("granite", 2, 32),
    ("mistral3", 2, 32),
    ("qwen35", 4, 32),
    ("deepseek2", 3, 32),
    ("lfm3", 5, 32),
    ("gpt-oss", 2, 32),
    // a71 (their f64 reference is `a71_moe_kit.rs`)
    ("mellum", 3, 32),
    ("minicpm5_moe", 3, 32),
];

fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A24_SYNTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn fixture(arch: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"))
}

/// The prompt: ids below 256 exist in every vocabulary of the table (bytes), whatever the tokenizer.
const PROMPT: [u32; 9] = [72, 101, 108, 108, 111, 32, 119, 111, 114];

fn finite(l: &[f32]) -> bool {
    l.iter().all(|x| x.is_finite())
}

fn bits(l: &[f32]) -> Vec<u32> {
    l.iter().map(|x| x.to_bits()).collect()
}

fn sequential(m: &Model, tokens: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    for (i, &t) in tokens.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == tokens.len());
    }
    s.logits.clone()
}

fn batched(m: &Model, tokens: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    m.forward_batch(&mut s, tokens, 0, true);
    s.logits.clone()
}

/// The tests of Laguna plant defects in the forward pass that `minicpm5_moe` shares, while they hold this lock.
fn laguna_turn(arch: &str) -> Option<std::sync::MutexGuard<'static, ()>> {
    (arch == "minicpm5_moe").then(|| crate::native::laguna::LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

#[test]
fn every_synthetic_architecture_loads_and_its_paths_agree() {
    for (arch, n_layer, n_embd) in FIXTURES {
        let _turn = laguna_turn(arch);
        let path = if plant() == 1 {
            // planted: a file that lost its tail must be refused by the loader
            let bytes = std::fs::read(fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
            let cut = super::new_arch_tests::tmp_path(&format!("synth-cut-{arch}"));
            std::fs::write(&cut, &bytes[..bytes.len() - 64]).unwrap();
            cut
        } else {
            fixture(arch)
        };
        let loaded = Model::load_with(&path, false);
        if plant() == 1 {
            std::fs::remove_file(&path).ok();
        }
        let m = loaded.unwrap_or_else(|e| panic!("{arch}: the loader refused the synthetic file: {e}"));
        assert_eq!(m.cfg.n_layer, n_layer, "{arch}: layers");
        assert_eq!(m.cfg.n_embd, n_embd, "{arch}: width");
        assert!(m.cfg.n_vocab >= 256, "{arch}: vocabulary {}", m.cfg.n_vocab);

        let mut seq = sequential(&m, &PROMPT);
        if plant() == 2 {
            seq[0] = f32::NAN;
        }
        assert_eq!(seq.len(), m.cfg.n_vocab, "{arch}: logits length");
        assert!(finite(&seq), "{arch}: the logits are not finite");
        assert!(seq.iter().any(|x| *x != seq[0]), "{arch}: all logits equal (the weights did not reach the output)");

        let mut tokens = PROMPT.to_vec();
        if plant() == 3 {
            tokens[4] = 33;
        }
        let bat = batched(&m, &tokens);
        assert_eq!(bits(&seq), bits(&bat), "{arch}: batch != token by token");
        assert_eq!(bits(&seq), bits(&sequential(&m, &PROMPT)), "{arch}: not deterministic");
        // the end of the prompt and the first token: a different last token must change the logits (the cache and the position are used)
        let other = sequential(&m, &[72, 101, 108, 108, 111, 32, 119, 111, 115]);
        assert_ne!(bits(&seq), bits(&other), "{arch}: the last token does not change the logits");
    }
}

#[test]
fn every_synthetic_architecture_also_runs_with_the_repacked_layout() {
    for (arch, _, _) in FIXTURES {
        let _turn = laguna_turn(arch);
        if plant() == 1 {
            return; // the load check above already uses the planted truncation
        }
        let m = Model::load_with(&fixture(arch), true).unwrap_or_else(|e| panic!("{arch}: repacked load refused: {e}"));
        let seq = sequential(&m, &PROMPT);
        assert!(finite(&seq), "{arch}: repacked logits are not finite");
        assert_eq!(bits(&seq), bits(&batched(&m, &PROMPT)), "{arch}: repacked batch != token by token");
    }
}
