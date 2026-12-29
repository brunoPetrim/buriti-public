//! REAL-model validation of the MLX / Hugging Face folder path (agent V). Ignored and environment-driven: it needs the
//! downloaded folders, which the repository does not carry.
//!
//!   BURITI_TEST_MLX=1
//!   BURITI_TEST_MLX_DIR=<mlx-models>\q4          (MLX affine 4-bit, group 64)
//!   BURITI_TEST_MLX_FLOAT_DIR=<mlx-models>\bf16  (the float parent: the reference)
//!   BURITI_TEST_MLX_GGUF=<models-dir>\Qwen3-0.6B-Q4_K_M.gguf   (optional: same model as GGUF, for the ratio of errors
//!                                                          and for the known-good token ids)
//!   BURITI_TEST_MLX_TEXTS=file.json                      (optional: JSON array of texts replacing the 3 defaults)
//!   BURITI_TEST_MLX_SCRATCH=dir  (refusal test: sub-folders yarn, notok, trunc, trunc_header, edited copies of the 4-bit folder)
//!
//! `cargo test mlx_real -- --ignored --nocapture --test-threads=1`
//!
//! Method (CLAUDE.md, principle 2): the error of each quantized model is measured against the float model, over EVERY position
//! of every prompt (teacher forcing, full-vocabulary log-softmax); the report gives mean and max |dlogprob| over the float
//! top-10 tokens, top-1 agreement, top-10 overlap, and the ratio MLX/GGUF. Token ids are compared with the GGUF tokenizer.

use std::path::{Path, PathBuf};

use crate::engine::ChatMsg;
use crate::native::model::Model;

/// Label of the MLX model and of the GGUF in the report lines (the 8-bit and Gemma runs set them; D154).
/// Multiplier of the two SANITY bounds on the mean |dlogprob| and the KL (default 1). The bounds were set for Qwen3 0.6B; a model whose 4-bit file
/// is intrinsically worse (Gemma 3 1B 4-bit, D154: 2.1 against 1.5 on three platforms, the same ratio to Q4_K_M as Qwen) gets a larger scale from the
/// workflow, which still fails on a repack bug (that gives several nats). Set `BURITI_TEST_MLX_BOUND_SCALE`, e.g. 2.
fn bound_scale() -> f64 {
    std::env::var("BURITI_TEST_MLX_BOUND_SCALE").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v >= 1.0 && *v <= 4.0).unwrap_or(1.0)
}

fn label(var: &str, default: &str) -> String {
    std::env::var(var).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string())
}

fn enabled() -> bool {
    std::env::var("BURITI_TEST_MLX").map(|v| v == "1").unwrap_or(false)
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name).ok().filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn texts() -> Vec<String> {
    if let Some(p) = env_path("BURITI_TEST_MLX_TEXTS") {
        return serde_json::from_str(&std::fs::read_to_string(p).expect("read BURITI_TEST_MLX_TEXTS")).expect("texts json");
    }
    vec![
        "The capital of France is".into(),
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return".into(),
        "In 1969, the first humans walked on the Moon. The mission was called".into(),
    ]
}

fn chat_msgs() -> Vec<ChatMsg> {
    vec![ChatMsg { role: "user".into(), content: "Hello! What is 12345 + 678?".into() }]
}

/// One prompt: ids of the prompt (text or chat template).
struct Prompt {
    name: String,
    ids: Vec<u32>,
}

fn build_prompts(m: &Model) -> Vec<Prompt> {
    let mut v: Vec<Prompt> = texts()
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let mut ids = m.tok.encode_plain(t);
            if let Some(b) = m.tok.bos() {
                ids.insert(0, b);
            }
            Prompt { name: format!("text{i}"), ids }
        })
        .collect();
    v.push(Prompt { name: "chat".into(), ids: m.tok.chat_prompt(&chat_msgs()) });
    v
}

fn log_softmax(l: &[f32]) -> Vec<f32> {
    let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + l.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
    l.iter().map(|&x| x - lse).collect()
}

fn argmax(l: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[b] {
            b = i;
        }
    }
    b
}

fn topk(l: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    idx.truncate(k);
    idx
}

/// log-softmax of the logits at every position of `ids` (token by token: the path that every kernel is proven equal to).
fn all_logprobs(m: &Model, ids: &[u32]) -> Vec<Vec<f32>> {
    let mut s = m.new_session(ids.len() + 16);
    let mut out = Vec::with_capacity(ids.len());
    for (pos, &t) in ids.iter().enumerate() {
        m.forward(&mut s, t, pos, true);
        out.push(log_softmax(&s.logits));
    }
    out
}

#[derive(Default, Clone, Debug)]
struct Stats {
    n: usize,
    sum_abs: f64,
    max_abs: f64,
    top1_agree: usize,
    top10_overlap: f64,
    sum_kl: f64,
}

impl Stats {
    fn add(&mut self, reference: &[f32], got: &[f32]) {
        let rt = topk(reference, 10);
        for &t in &rt {
            let d = (reference[t] - got[t]).abs() as f64;
            self.sum_abs += d;
            if d > self.max_abs {
                self.max_abs = d;
            }
        }
        self.n += 1;
        if argmax(reference) == argmax(got) {
            self.top1_agree += 1;
        }
        let gt = topk(got, 10);
        self.top10_overlap += rt.iter().filter(|t| gt.contains(t)).count() as f64 / 10.0;
        // KL(reference || got) over the whole vocabulary
        self.sum_kl += reference.iter().zip(got).map(|(&r, &g)| { let p = (r as f64).exp(); p * (r as f64 - g as f64) }).sum::<f64>();
    }
    fn mean_abs(&self) -> f64 {
        self.sum_abs / (self.n * 10).max(1) as f64
    }
    fn mean_kl(&self) -> f64 {
        self.sum_kl / self.n.max(1) as f64
    }
    fn line(&self, label: &str) -> String {
        format!(
            "{label}: positions={} mean|dlp|(top10)={:.4} max|dlp|={:.4} KL={:.5} top1={}/{} ({:.1}%) top10_overlap={:.1}%",
            self.n,
            self.mean_abs(),
            self.max_abs,
            self.mean_kl(),
            self.top1_agree,
            self.n,
            100.0 * self.top1_agree as f64 / self.n.max(1) as f64,
            100.0 * self.top10_overlap / self.n.max(1) as f64
        )
    }
}

fn greedy(m: &Model, ids: &[u32], n: usize) -> Vec<u32> {
    let mut s = m.new_session(ids.len() + n + 8);
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
        i = end;
    }
    let mut out = Vec::new();
    let mut pos = ids.len();
    for _ in 0..n {
        let t = argmax(&s.logits) as u32;
        out.push(t);
        m.forward(&mut s, t, pos, true);
        pos += 1;
    }
    out
}

fn dir_or_skip(name: &str) -> Option<PathBuf> {
    let p = env_path(name);
    if p.is_none() {
        eprintln!("{name} not set: skipped");
    }
    p
}

fn load(p: &Path) -> Model {
    Model::load(p).unwrap_or_else(|e| panic!("load {}: {e}", p.display()))
}

/// Logprobs of every prompt position for one model, plus its prompt ids (the model is dropped afterwards: RAM).
fn run_model(p: &Path) -> (Vec<Prompt>, Vec<Vec<Vec<f32>>>) {
    let m = load(p);
    let prompts = build_prompts(&m);
    let lps = prompts.iter().map(|pr| all_logprobs(&m, &pr.ids)).collect();
    (prompts, lps)
}

#[test]
#[ignore]
fn mlx_real_model_matches_float_reference() {
    if !enabled() {
        eprintln!("BURITI_TEST_MLX != 1: skipped");
        return;
    }
    let (Some(q4), Some(fl)) = (dir_or_skip("BURITI_TEST_MLX_DIR"), dir_or_skip("BURITI_TEST_MLX_FLOAT_DIR")) else { return };
    let gguf = env_path("BURITI_TEST_MLX_GGUF").filter(|p| p.is_file());
    let (lm, lg) = (label("BURITI_TEST_MLX_LABEL", "MLX4"), label("BURITI_TEST_MLX_GGUF_LABEL", "Q4_K_M"));

    // 1. float reference
    let (fprompts, flp) = run_model(&fl);
    // 2. MLX 4-bit
    let (qprompts, qlp) = run_model(&q4);
    // token ids: float folder, MLX folder and (when present) the GGUF tokenizer must agree exactly
    for (a, b) in fprompts.iter().zip(&qprompts) {
        assert_eq!(a.ids, b.ids, "prompt ids differ between the float and the MLX folder ({})", a.name);
    }
    let mut ids_report = Vec::new();
    let (gprompts, glp) = match &gguf {
        Some(g) => {
            let (gp, gl) = run_model(g);
            for (a, b) in gp.iter().zip(&qprompts) {
                println!("IDS {} folder={:?}", b.name, b.ids);
                assert_eq!(a.ids, b.ids, "token ids of the folder tokenizer differ from the GGUF tokenizer ({})", a.name);
                ids_report.push(format!("{}:{} ids equal", a.name, a.ids.len()));
            }
            (gp, Some(gl))
        }
        None => {
            eprintln!("BURITI_TEST_MLX_GGUF not set / missing: no known-good ids and no GGUF ratio");
            (Vec::new(), None)
        }
    };
    let _ = gprompts;
    println!("TOKEN IDS vs GGUF tokenizer: {}", if ids_report.is_empty() { "not checked".into() } else { ids_report.join("; ") });

    // 3. errors against the float reference. Position 0 of a prompt (the first token, no context: an attention-sink position
    //    with huge activations) is reported apart; the TOTAL lines cover positions >= 1.
    let mut tot_q = Stats::default();
    let mut tot_g = Stats::default();
    let mut direct = Stats::default(); // MLX 4-bit against the GGUF (no float involved)
    let (mut p0_q, mut p0_g) = (Stats::default(), Stats::default());
    for (pi, pr) in qprompts.iter().enumerate() {
        let (mut sq, mut sg) = (Stats::default(), Stats::default());
        for pos in 0..pr.ids.len() {
            let (tq, tg) = if pos == 0 { (&mut p0_q, &mut p0_g) } else { (&mut tot_q, &mut tot_g) };
            tq.add(&flp[pi][pos], &qlp[pi][pos]);
            if pos > 0 {
                sq.add(&flp[pi][pos], &qlp[pi][pos]);
            }
            let mut line = format!("POS {} {pos:>2} id={:<6} float_top1={:<6} mlx_top1={:<6}", pr.name, pr.ids[pos], argmax(&flp[pi][pos]), argmax(&qlp[pi][pos]));
            if let Some(g) = &glp {
                tg.add(&flp[pi][pos], &g[pi][pos]);
                if pos > 0 {
                    sg.add(&flp[pi][pos], &g[pi][pos]);
                    direct.add(&g[pi][pos], &qlp[pi][pos]);
                }
                line += &format!(" gguf_top1={:<6}", argmax(&g[pi][pos]));
            }
            println!("{line} float_lp_top1={:.3}", flp[pi][pos][argmax(&flp[pi][pos])]);
        }
        println!("{}", sq.line(&format!("{lm} vs bf16 [{}, pos>=1]", pr.name)));
        if glp.is_some() {
            println!("{}", sg.line(&format!("{lg} vs bf16 [{}, pos>=1]", pr.name)));
        }
    }
    println!("{}", p0_q.line(&format!("{lm} vs bf16 [pos 0 only]")));
    println!("{}", tot_q.line(&format!("{lm} vs bf16 [TOTAL pos>=1]")));
    if glp.is_some() {
        println!("{}", p0_g.line(&format!("{lg} vs bf16 [pos 0 only]")));
        println!("{}", tot_g.line(&format!("{lg} vs bf16 [TOTAL pos>=1]")));
        println!("{}", direct.line(&format!("{lm} vs {lg} (direct, no float) [pos>=1]")));
        println!(
            "RATIO of errors {lm}/{lg}: mean|dlp| {:.2}x, KL {:.2}x (4-bit: a Q4_1-class format is expected to be somewhat less accurate than Q4_K_M; 8-bit: about 1x against Q8_0)",
            tot_q.mean_abs() / tot_g.mean_abs().max(1e-12),
            tot_q.mean_kl() / tot_g.mean_kl().max(1e-12)
        );
    }

    // 4. SANITY bounds on positions >= 1 (set from the first real run with a wide margin; NOT a quality claim). A repack bug
    //    (nibble order, skipped bias, Q/K permutation) gives errors of several nats and fails them.
    let n = tot_q.n as f64;
    assert!(tot_q.mean_abs() < 1.5 * bound_scale(), "mean |dlogprob| {:.4} >= {}", tot_q.mean_abs(), 1.5 * bound_scale());
    assert!(tot_q.mean_kl() < 0.5 * bound_scale(), "mean KL {:.4} >= {}", tot_q.mean_kl(), 0.5 * bound_scale());
    assert!(tot_q.top1_agree as f64 / n >= 0.7, "top-1 agreement {}/{} < 70%", tot_q.top1_agree, tot_q.n);
}

/// No float parent fits in memory (Mistral 7B bf16 is 14.5 GB): the MLX folder against the GGUF of the same model ONLY, plus
/// the token ids of the prompts. Weaker than `mlx_real_model_matches_float_reference`: the difference is the sum of the two
/// quantization errors, so it is judged against the known size of a Q4_K_M error (0.05 to 0.2 in mean logprob), not against 0.
/// BURITI_TEST_MLX=1 BURITI_TEST_MLX_DIR=<folder> BURITI_TEST_MLX_GGUF=<gguf> [BURITI_TEST_MLX_LABEL / _GGUF_LABEL]
#[test]
#[ignore]
fn mlx_real_model_direct_against_gguf() {
    if !enabled() {
        return;
    }
    let (Some(q), Some(g)) = (dir_or_skip("BURITI_TEST_MLX_DIR"), dir_or_skip("BURITI_TEST_MLX_GGUF")) else { return };
    let (lm, lg) = (label("BURITI_TEST_MLX_LABEL", "MLX4"), label("BURITI_TEST_MLX_GGUF_LABEL", "GGUF"));
    let (qp, qlp) = run_model(&q);
    let (gp, glp) = run_model(&g);
    let mut direct = Stats::default();
    let mut ids_ok = 0;
    for (pi, (a, b)) in gp.iter().zip(&qp).enumerate() {
        println!("IDS {} folder={:?}", b.name, b.ids);
        assert_eq!(a.ids, b.ids, "token ids of the folder tokenizer differ from the GGUF tokenizer ({})", a.name);
        ids_ok += 1;
        let mut s = Stats::default();
        for pos in 1..a.ids.len() {
            direct.add(&glp[pi][pos], &qlp[pi][pos]);
            s.add(&glp[pi][pos], &qlp[pi][pos]);
            println!("POS {} {pos:>2} id={:<6} gguf_top1={:<6} mlx_top1={:<6}", a.name, a.ids[pos], argmax(&glp[pi][pos]), argmax(&qlp[pi][pos]));
        }
        println!("{}", s.line(&format!("{lm} vs {lg} (direct) [{}, pos>=1]", a.name)));
    }
    println!("TOKEN IDS vs GGUF tokenizer: {ids_ok} prompts equal");
    println!("{}", direct.line(&format!("{lm} vs {lg} (direct, no float) [TOTAL pos>=1]")));
    assert!(direct.mean_abs() < 1.5 * bound_scale() && direct.top1_agree as f64 / direct.n as f64 >= 0.6, "direct difference too large: {}", direct.line("direct"));
}

/// Resident memory of this process now, bytes.
fn rss_bytes() -> u64 {
    let pid = sysinfo::Pid::from_u32(std::process::id());
    let mut sys = sysinfo::System::new();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    sys.process(pid).map(|p| p.memory()).unwrap_or(0)
}

/// Refusals on real folders (scratch copies made by hand, see BURITI_TEST_MLX_SCRATCH with the sub-folders `yarn`, `notok`,
/// `trunc`, `trunc_header`): each must be an `Err` with its code, never a panic. Since a71 a COMPLETE yarn block is
/// accepted on Qwen2/Qwen3, so the `yarn` copy must leave out `original_max_position_embeddings`.
#[test]
#[ignore]
fn mlx_real_model_refusals() {
    if !enabled() {
        return;
    }
    let Some(root) = dir_or_skip("BURITI_TEST_MLX_SCRATCH") else { return };
    for (sub, want) in [("yarn", "err_hf_rope"), ("notok", "err_hf_tokenizer_file"), ("trunc", ""), ("trunc_header", "")] {
        let dir = root.join(sub);
        let r = std::panic::catch_unwind(|| Model::load(&dir));
        match r {
            Err(_) => panic!("PANIC loading {sub}: a bad folder must be an error"),
            Ok(Ok(_)) => panic!("{sub}: the folder was accepted, it must be refused"),
            Ok(Err(e)) => {
                println!("REFUSAL {sub}: {e}");
                assert!(want.is_empty() || e.contains(want), "{sub}: expected {want}, got {e}");
            }
        }
    }
}

#[test]
#[ignore]
fn mlx_real_model_generates_and_speed() {
    if !enabled() {
        return;
    }
    let Some(q4) = dir_or_skip("BURITI_TEST_MLX_DIR") else { return };
    let rss0 = rss_bytes();
    let t0 = std::time::Instant::now();
    let m = load(&q4);
    println!("LOAD {:.2}s", t0.elapsed().as_secs_f64());
    println!("RSS before load {} MiB, after load {} MiB", rss0 >> 20, rss_bytes() >> 20);
    let prompts = build_prompts(&m);
    let chat = prompts.last().unwrap();
    let out = greedy(&m, &chat.ids, 32);
    println!("GREEDY chat 32 tokens ids={out:?}");
    println!("GREEDY text: {:?}", m.tok.render_all(&out));
    if let Some(fl) = env_path("BURITI_TEST_MLX_FLOAT_DIR") {
        let mf = load(&fl);
        let outf = greedy(&mf, &chat.ids, 32);
        println!("GREEDY float chat ids={outf:?}");
        println!("GREEDY float text: {:?}", mf.tok.render_all(&outf));
    }
    let p0 = &prompts[0];
    let out0 = greedy(&m, &p0.ids, 32);
    println!("GREEDY text0 {:?} -> {:?}", m.tok.render_all(&p0.ids), m.tok.render_all(&out0));
    // speed: a ~256-token prompt (repeated text), then 32 generated tokens
    let long: Vec<u32> = {
        let base = m.tok.encode_plain("The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills. ");
        let mut v = Vec::new();
        while v.len() < 256 {
            v.extend_from_slice(&base);
        }
        v.truncate(256);
        v
    };
    for round in 0..2 {
        let mut s = m.new_session(long.len() + 64);
        let t = std::time::Instant::now();
        let mut i = 0;
        while i < long.len() {
            let end = (i + 32).min(long.len());
            m.forward_batch(&mut s, &long[i..end], i, end == long.len());
            i = end;
        }
        let pre = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut pos = long.len();
        for _ in 0..32 {
            let tk = argmax(&s.logits) as u32;
            m.forward(&mut s, tk, pos, true);
            pos += 1;
        }
        let gen = t.elapsed().as_secs_f64();
        println!("SPEED round {round}: prefill {} tok in {:.2}s = {:.1} tok/s; generation 32 tok in {:.2}s = {:.1} tok/s", long.len(), pre, long.len() as f64 / pre, gen, 32.0 / gen);
    }
}

/// ROADMAP 102, the PAIRED measurement: the MLX 4-bit and the MLX 8-bit folder of the SAME model in ONE process, the prefill and the generation of the two
/// interleaved (4, 8, 8, 4, 4, 8, ...) so that a noisy runner hits both alike, and the ratio of every round with its median. Needs BURITI_TEST_MLX=1,
/// BURITI_TEST_MLX_DIR (4-bit) and BURITI_TEST_MLX_DIR8 (8-bit). The numbers of a shared runner are an indication, never a speed claim.
#[test]
#[ignore]
fn mlx_paired_prefill_4bit_vs_8bit() {
    if !enabled() {
        return;
    }
    let Some(d4) = dir_or_skip("BURITI_TEST_MLX_DIR") else { return };
    let Some(d8) = dir_or_skip("BURITI_TEST_MLX_DIR8") else { return };
    let (m4, m8) = (load(&d4), load(&d8));
    let base = m4.tok.encode_plain("The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills. ");
    assert_eq!(base, m8.tok.encode_plain("The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills. "), "the two folders must tokenize alike");
    let mut long: Vec<u32> = Vec::new();
    while long.len() < 256 {
        long.extend_from_slice(&base);
    }
    long.truncate(256);
    let speed = |m: &Model| -> (f64, f64) {
        let mut s = m.new_session(long.len() + 64);
        let t = std::time::Instant::now();
        let mut i = 0;
        while i < long.len() {
            let end = (i + 32).min(long.len());
            m.forward_batch(&mut s, &long[i..end], i, end == long.len());
            i = end;
        }
        let pre = long.len() as f64 / t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut pos = long.len();
        for _ in 0..32 {
            let tk = argmax(&s.logits) as u32;
            m.forward(&mut s, tk, pos, true);
            pos += 1;
        }
        (pre, 32.0 / t.elapsed().as_secs_f64())
    };
    // one warm-up of each (page cache, thread pool), not counted
    let _ = (speed(&m4), speed(&m8));
    let (mut rp, mut rg): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for round in 0..5 {
        let (a, b) = if round % 2 == 0 {
            let a = speed(&m4);
            (a, speed(&m8))
        } else {
            let b = speed(&m8);
            (speed(&m4), b)
        };
        println!("PAIRED round {round}: 4-bit prefill {:.1} tok/s generation {:.1} tok/s | 8-bit prefill {:.1} tok/s generation {:.1} tok/s | 4-bit over 8-bit: prefill {:.2}, generation {:.2}", a.0, a.1, b.0, b.1, a.0 / b.0, a.1 / b.1);
        rp.push(a.0 / b.0);
        rg.push(a.1 / b.1);
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    println!("PAIRED median of 5 rounds: 4-bit over 8-bit: prefill {:.2}, generation {:.2} (below 1 = the 4-bit is slower)", med(&mut rp), med(&mut rg));
}

/// BURITI_TEST_MLX=1 BURITI_TEST_MLX_DIR=<folder>. D159 (validate-real, Qwen3-1.7B 8-bit): loads the folder with the own engine and
/// completes "The capital of France is" greedily (a plain completion, no chat template, so no thinking block). It asserts that the
/// completion has the full length, is not degenerate (several distinct tokens) and names Paris. The 40-character excerpt printed
/// is for reading the log; the timing is from a noisy runner, NOT a speed claim.
#[test]
#[ignore]
fn mlx_real_model_answers_a_short_prompt() {
    if !enabled() {
        return;
    }
    let Some(dir) = dir_or_skip("BURITI_TEST_MLX_DIR") else { return };
    let rss0 = rss_bytes();
    let t0 = std::time::Instant::now();
    let m = load(&dir);
    println!("LOAD {:.2}s", t0.elapsed().as_secs_f64());
    println!("RSS before load {} MiB, after load {} MiB", rss0 >> 20, rss_bytes() >> 20);
    let mut ids = m.tok.encode_plain("The capital of France is");
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    let t = std::time::Instant::now();
    let out = greedy(&m, &ids, 16);
    let secs = t.elapsed().as_secs_f64();
    let text = m.tok.render_all(&out);
    let distinct = out.iter().collect::<std::collections::HashSet<_>>().len();
    let paris = text.contains("Paris");
    println!("ANSWER {} prompt tokens, {} generated, {} distinct, {:.2}s (noisy): {:?}", ids.len(), out.len(), distinct, secs, text.chars().take(40).collect::<String>());
    println!("ANSWER check: contains Paris {paris}, distinct tokens {distinct}");
    assert_eq!(out.len(), 16, "the completion must have the requested length");
    assert!(!text.trim().is_empty(), "the completion is empty");
    assert!(distinct >= 4, "degenerate completion: only {distinct} distinct tokens in 16");
    assert!(paris, "the completion of 'The capital of France is' does not name Paris");
}

// ---- UTF-8 byte order mark in the JSON files of a folder (found on the real-folder refusal run: a config.json saved by an
// editor on Windows with a BOM was refused as "not valid JSON"). Normal tests on tiny synthetic folders.

fn prepend_bom(path: &Path) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(!b.starts_with(&[0xEF, 0xBB, 0xBF]), "fixture already has a BOM");
    let mut v = vec![0xEF, 0xBB, 0xBF];
    v.extend_from_slice(&b);
    std::fs::write(path, v).unwrap();
}

#[test]
fn config_json_with_a_utf8_bom_loads() {
    use super::arch::{build_virtual_gguf, BuildOpts};
    use super::testkit_model::{spec_qwen3, tiny_mlx_dir, toy_tokenizer_meta};
    let spec = spec_qwen3();
    let dir = tiny_mlx_dir(&spec, 7, 32);
    let opts = || BuildOpts { tokenizer_meta: Some(toy_tokenizer_meta(&spec)), ..Default::default() };
    build_virtual_gguf(&dir, &opts()).expect("the fixture without a BOM must load");
    prepend_bom(&dir.join("config.json"));
    if let Err(e) = build_virtual_gguf(&dir, &opts()) {
        panic!("config.json with a UTF-8 BOM must load: {e}");
    }
}

#[test]
fn tokenizer_json_with_a_utf8_bom_loads() {
    use super::testkit::{tmp_dir, write_text};
    use super::testkit_tok::toy_tokenizer_json;
    let d = tmp_dir("tok-bom");
    write_text(&d.path, "tokenizer.json", &toy_tokenizer_json(44, &[("<|endoftext|>", true)]));
    super::tokenizer::tokenizer_meta(&d.path, "qwen2", 301).expect("the fixture without a BOM must load");
    prepend_bom(&d.path.join("tokenizer.json"));
    if let Err(e) = super::tokenizer::tokenizer_meta(&d.path, "qwen2", 301) {
        panic!("tokenizer.json with a UTF-8 BOM must load: {e}");
    }
}

#[test]
fn safetensors_index_with_a_utf8_bom_loads() {
    use super::safetensors::{write_safetensors, StDir, StDtype, INDEX_NAME};
    let d = super::testkit::tmp_dir("st-idx-bom");
    write_safetensors(&d.path.join("model-00001-of-00002.safetensors"), &[("a", StDtype::U8, &[2], &[1, 2])], None);
    write_safetensors(&d.path.join("model-00002-of-00002.safetensors"), &[("b", StDtype::U8, &[2], &[1, 2])], None);
    let idx = br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#;
    let mut v = vec![0xEF, 0xBB, 0xBF];
    v.extend_from_slice(idx);
    std::fs::write(d.path.join(INDEX_NAME), v).unwrap();
    let st = StDir::open(&d.path).expect("an index with a UTF-8 BOM must load");
    assert_eq!(st.names().count(), 2);
}

/// D154: how much error the 8-bit -> Q8_0 requantization adds on a REAL model, tensor by tensor and in total, against the
/// float parent: `e_src` = MLX 8-bit values vs the float weights (the error the MLX file already has), `e_req` = Q8_0 vs the
/// MLX 8-bit values (what this load adds), `e_tot` = Q8_0 vs the float weights. Root mean square over all elements.
/// BURITI_TEST_MLX=1 BURITI_TEST_MLX_DIR=<8-bit folder> BURITI_TEST_MLX_FLOAT_DIR=<float folder of the same model>
#[test]
#[ignore]
fn mlx_real_8bit_requantization_error_against_the_float_weights() {
    use super::mlx::{dequant_ref, requantize_q8_0, spec_of};
    use super::safetensors::{StDir, StDtype};
    if !enabled() {
        return;
    }
    let (Some(q), Some(f)) = (dir_or_skip("BURITI_TEST_MLX_DIR"), dir_or_skip("BURITI_TEST_MLX_FLOAT_DIR")) else { return };
    let (sq, sf) = (StDir::open(&q).expect("open 8-bit"), StDir::open(&f).expect("open float"));
    let (mut s_src, mut s_req, mut s_tot, mut s_ref, mut n) = (0f64, 0f64, 0f64, 0f64, 0u64);
    let mut worst_ratio = 0f64;
    let names: Vec<String> = sq.names().map(|s| s.to_string()).collect();
    let mut tensors = 0;
    for name in names.iter().filter(|n| n.ends_with(".weight")) {
        let prefix = name.trim_end_matches(".weight");
        let (Some(w), Some(s), Some(b)) = (sq.get(name), sq.get(&format!("{prefix}.scales")), sq.get(&format!("{prefix}.biases"))) else { continue };
        let spec = spec_of(&w.shape, &s.shape, Some(super::mlx::QuantSpec { bits: 8, group: 64 })).unwrap();
        assert_eq!(spec.bits, 8, "{name}");
        let (rows, cols) = (w.shape[0], w.shape[1] * 4);
        let fl = sf.get(name).unwrap_or_else(|| panic!("float parent lacks {name}"));
        assert_eq!(fl.shape, vec![rows, cols], "{name}");
        let fb = sf.bytes(fl);
        let fval = |i: usize| -> f32 {
            match fl.dtype {
                StDtype::BF16 => f32::from_bits((u16::from_le_bytes([fb[2 * i], fb[2 * i + 1]]) as u32) << 16),
                StDtype::F16 => crate::native::quant::f16_to_f32(u16::from_le_bytes([fb[2 * i], fb[2 * i + 1]])),
                _ => f32::from_le_bytes([fb[4 * i], fb[4 * i + 1], fb[4 * i + 2], fb[4 * i + 3]]),
            }
        };
        let (wb, sb, bb) = (sq.bytes(w), sq.bytes(s), sq.bytes(b));
        let mut deq = vec![0f32; rows * cols];
        dequant_ref(wb, sb, s.dtype, bb, b.dtype, rows, cols, 8, spec.group, &mut deq).unwrap();
        let mut out = vec![0u8; rows * cols / 32 * 34];
        requantize_q8_0(wb, sb, s.dtype, bb, b.dtype, rows, cols, spec.group, None, &mut out).unwrap();
        let mut back = vec![0f32; rows * cols];
        crate::native::quant::dequant_row(crate::native::gguf::Dtype::Q8_0, &out, &mut back);
        let (mut a, mut r, mut t, mut rf) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..rows * cols {
            let x = fval(i) as f64;
            a += (deq[i] as f64 - x).powi(2);
            r += (back[i] as f64 - deq[i] as f64).powi(2);
            t += (back[i] as f64 - x).powi(2);
            rf += x * x;
        }
        let nn = (rows * cols) as f64;
        worst_ratio = worst_ratio.max((r / nn).sqrt() / (a / nn).sqrt().max(1e-30));
        s_src += a;
        s_req += r;
        s_tot += t;
        s_ref += rf;
        n += (rows * cols) as u64;
        tensors += 1;
    }
    assert!(tensors > 100, "{tensors} tensors");
    let rms = |x: f64| (x / n as f64).sqrt();
    println!("8-bit weights over {tensors} tensors, {n} elements: rms of the float weights {:.6}", rms(s_ref));
    println!("e_src (MLX 8-bit vs float)   rms {:.3e} = {:.3}% of the weight rms", rms(s_src), 100.0 * (s_src / s_ref).sqrt());
    println!("e_req (Q8_0 vs MLX 8-bit)    rms {:.3e} = {:.3}% of the weight rms", rms(s_req), 100.0 * (s_req / s_ref).sqrt());
    println!("e_tot (Q8_0 vs float)        rms {:.3e} = {:.3}% of the weight rms", rms(s_tot), 100.0 * (s_tot / s_ref).sqrt());
    println!("e_req / e_src overall {:.3}x, worst tensor {:.3}x; e_tot / e_src {:.3}x", (s_req / s_src).sqrt(), worst_ratio, (s_tot / s_src).sqrt());
    assert!((s_req / s_src).sqrt() < 2.0, "the requantization error is not bounded by about twice the source error");
}

/// D154: a prompt LONGER than Gemma 3's sliding window (512), prefilled in batches, last position only: the folder model against
/// the llama.cpp-converted GGUF of the same model. Short prompts never exercise the window. The prompt hides a secret word at the
/// start and asks for it after about 700 tokens, so the global layers matter and the local ones must not see the start.
/// BURITI_TEST_MLX=1 BURITI_TEST_MLX_DIR=<folder> BURITI_TEST_MLX_GGUF=<gguf> [BURITI_TEST_MLX_LABEL / _GGUF_LABEL]
#[test]
#[ignore]
fn mlx_real_model_long_prompt_last_position() {
    if !enabled() {
        return;
    }
    let (Some(a), Some(b)) = (dir_or_skip("BURITI_TEST_MLX_DIR"), dir_or_skip("BURITI_TEST_MLX_GGUF")) else { return };
    let (la, lb) = (label("BURITI_TEST_MLX_LABEL", "folder"), label("BURITI_TEST_MLX_GGUF_LABEL", "GGUF"));
    let numbers: Vec<String> = (1..=420).map(|i| i.to_string()).collect();
    let text = format!("Remember the secret word: guarana. Now count: {}. The secret word was", numbers.join(","));
    let mut last: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
    for p in [&a, &b] {
        let m = load(p);
        let mut ids = m.tok.encode_plain(&text);
        if let Some(bos) = m.tok.bos() {
            ids.insert(0, bos);
        }
        let mut s = m.new_session(ids.len() + 16);
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        println!("{}: {} prompt tokens, top1 id {} = {:?}", p.display(), ids.len(), argmax(&s.logits), m.tok.render_all(&[argmax(&s.logits) as u32]));
        last.push((ids, log_softmax(&s.logits)));
    }
    assert_eq!(last[0].0, last[1].0, "the two tokenizers must give the same ids");
    assert!(last[0].0.len() > 700, "the prompt has to pass the 512-token window clearly ({} tokens)", last[0].0.len());
    let mut st = Stats::default();
    st.add(&last[1].1, &last[0].1);
    println!("{}", st.line(&format!("{la} vs {lb} [last position of a {}-token prompt]", last[0].0.len())));
}

/// Safetensors tab (m6, 2026-12-08): a plain FLOAT folder through the entry the tab uses (`Model::load(folder)` -> `open_dir`), checks that
/// need no llama.cpp: greedy 32 tokens of the chat prompt (printed, read by a person), and, when a GGUF of the same model is given,
/// the token ids of 3 texts and of the chat prompt against that GGUF's tokenizer and the logits against it at every position
/// (teacher forcing, full-vocabulary log-softmax; the reference is the GGUF, so the lines read "folder vs GGUF").
///   BURITI_TEST_ST_DIR=<float folder>   [BURITI_TEST_ST_GGUF=<F16 or Q8_0 GGUF of the same model>] [BURITI_TEST_ST_GGUF_LABEL=F16]
/// `cargo test st_real -- --ignored --nocapture --test-threads=1`. One model in memory at a time.
#[test]
#[ignore]
fn st_real_float_folder_greedy_ids_and_logits() {
    let Some(dir) = dir_or_skip("BURITI_TEST_ST_DIR") else { return };
    let gguf = env_path("BURITI_TEST_ST_GGUF").filter(|p| p.is_file());
    st_real_one(&dir, gguf.as_deref(), &label("BURITI_TEST_ST_GGUF_LABEL", "GGUF"));
}

/// Several models in one run (one cargo invocation): `BURITI_TEST_ST_LIST` = a JSON file `[{"dir","ids_gguf","ref_gguf","label"}]`
/// (`ids_gguf`: any GGUF of the same model, for the token ids; `ref_gguf`: an F16/Q8_0 GGUF for the logits; both optional).
/// Per model: `st_real_one`, then the converter check (keep and F16 files bit-identical to the loader, ids against `ids_gguf`).
/// `BURITI_TEST_ST_SCRATCH` = where the converted files are written (and removed).
#[test]
#[ignore]
fn st_real_all() {
    let Some(list) = dir_or_skip("BURITI_TEST_ST_LIST") else { return };
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(list).expect("read list")).expect("list json");
    let scratch = env_path("BURITI_TEST_ST_SCRATCH").unwrap_or_else(std::env::temp_dir);
    for e in v.as_array().expect("array") {
        let dir = PathBuf::from(e["dir"].as_str().unwrap());
        let p = |k: &str| e[k].as_str().map(PathBuf::from).filter(|p| p.is_file());
        println!("=================== {}", dir.display());
        st_real_one(&dir, p("ref_gguf").as_deref(), e["label"].as_str().unwrap_or("GGUF"));
        println!("--- converter check (keep and F16, bit-identical to the loader; ids against the GGUF)");
        crate::hfmodel::arch::convert::tests::convert_real_check(&dir, p("ids_gguf").or_else(|| p("ref_gguf")), scratch.clone());
        println!("--- converter check passed for {}", dir.display());
    }
}

fn st_real_one(dir: &Path, gguf: Option<&Path>, lg: &str) {
    let dir = dir.to_path_buf();
    let t0 = std::time::Instant::now();
    let m = load(&dir);
    println!("loaded {} in {:?}", dir.display(), t0.elapsed());
    let prompts = build_prompts(&m);
    for p in &prompts {
        println!("{}: {} ids", p.name, p.ids.len());
    }
    let chat = prompts.last().unwrap();
    let out = greedy(&m, &chat.ids, 32);
    println!("GREEDY32 {:?}", m.tok.render_all(&out));
    assert!(out.len() == 32);
    let folder_lps: Vec<Vec<Vec<f32>>> = prompts.iter().map(|pr| all_logprobs(&m, &pr.ids)).collect();
    let folder_ids: Vec<Vec<u32>> = prompts.iter().map(|p| p.ids.clone()).collect();
    drop(m);
    let Some(g) = gguf else {
        println!("no GGUF given: ids and logits not compared");
        return;
    };
    let r = load(g);
    let rp = build_prompts(&r);
    for (a, b) in folder_ids.iter().zip(&rp) {
        assert_eq!(a, &b.ids, "token ids differ from the GGUF tokenizer on {}", b.name);
    }
    println!("token ids EQUAL to the {lg} GGUF on {} prompts (3 texts + the chat prompt)", rp.len());
    let mut all = Stats::default();
    let mut first = Stats::default();
    for (pi, pr) in rp.iter().enumerate() {
        let ref_lps = all_logprobs(&r, &pr.ids);
        for (pos, (rl, fl)) in ref_lps.iter().zip(&folder_lps[pi]).enumerate() {
            if pos == 0 { first.add(rl, fl) } else { all.add(rl, fl) }
        }
    }
    println!("{}", all.line(&format!("folder vs {lg} [positions >= 1]")));
    println!("{}", first.line(&format!("folder vs {lg} [position 0 of each prompt]")));
}
