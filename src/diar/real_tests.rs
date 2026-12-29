//! The real files on a real recording. Ignored: it needs the two ONNX files and a WAV. Without the variables it only says what is missing.
//!
//! `BURITI_DIAR_DIR`     the folder with `segmentation.onnx` and `embedding.onnx` (`models/diar/speakers` of the app)
//! `BURITI_DIAR_WAV`     a WAV with two or more voices (30 to 60 s is enough)
//! `BURITI_DIAR_PEOPLE`  how many people talk in it; the test fails when the answer has another number (optional)
//! `BURITI_DIAR_EXACT`   `0` skips the slow way of the references (about ten times more work on the second model)

use std::{path::PathBuf, sync::atomic::AtomicBool, time::Instant};

use super::{
    assign, diarize,
    embed::speaker_vectors,
    fbank,
    join::label,
    nets::{EmbNet, OnnxEmb, OnnxSeg},
    segment, turns, Mode, Options,
};

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.trim().is_empty())
}

#[test]
#[ignore = "needs the real speaker models and a recording: see the top of the file"]
fn a70_diar_real_files() {
    let (Some(dir), Some(wav)) = (env("BURITI_DIAR_DIR").map(PathBuf::from), env("BURITI_DIAR_WAV")) else {
        eprintln!("NOT RUN: set BURITI_DIAR_DIR and BURITI_DIAR_WAV");
        return;
    };
    let audio = crate::wavconv::to_16k_mono(&std::fs::read(&wav).expect("the WAV")).expect("a WAV the app reads");
    let secs = audio.len() as f64 / 16_000.0;
    let cancel = AtomicBool::new(false);
    let t = Instant::now();
    let seg = OnnxSeg::load(&dir.join("segmentation.onnx")).expect("segmentation.onnx");
    let emb = OnnxEmb::load(&dir.join("embedding.onnx")).expect("embedding.onnx");
    println!("audio {secs:.1} s; both files loaded in {:.2} s", t.elapsed().as_secs_f64());

    // our own pooling and last layer against the ones inside the graph, over every frame of the first seconds
    let part = &audio[..audio.len().min(5 * 16_000)];
    let mut feats = fbank::fbank(part);
    fbank::remove_mean(&mut feats);
    let n = fbank::frame_count(part.len());
    let whole = emb.whole_graph(feats.clone(), n, &cancel).expect("the whole graph");
    let (rows, cols, data) = emb.trunk(feats, n, &cancel).expect("the trunk");
    assert_eq!(cols, n.div_ceil(8));
    let mut stats = vec![0f32; rows * 2];
    for (r, row) in data.chunks_exact(cols).enumerate() {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols as f64;
        let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / (cols - 1) as f64;
        stats[r] = mean as f32;
        stats[rows + r] = (var + 1e-8).sqrt() as f32;
    }
    let ours = emb.project(&stats).expect("the last layer");
    let worst = ours.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("own pooling against the graph: largest difference {worst:.6} over {} values", ours.len());
    assert!(ours.len() == whole.len() && worst < 1e-2, "the pooling is not the one of the graph");

    let t = Instant::now();
    let windows = segment::run(&seg, &audio, &cancel).expect("segmentation");
    println!("segmentation: {} windows in {:.2} s", windows.len(), t.elapsed().as_secs_f64());

    let exact = env("BURITI_DIAR_EXACT").as_deref() != Some("0");
    let t = Instant::now();
    let shared = speaker_vectors(&emb, &audio, &windows, Mode::Shared, &cancel).expect("vectors");
    println!("vectors, trunk once: {} in {:.2} s", shared.len(), t.elapsed().as_secs_f64());
    if exact {
        let t = Instant::now();
        let slow = speaker_vectors(&emb, &audio, &windows, Mode::Exact, &cancel).expect("vectors, one trunk per window");
        println!("vectors, trunk per window: {} in {:.2} s", slow.len(), t.elapsed().as_secs_f64());
        let cos: Vec<f32> = shared.iter().filter_map(|a| slow.iter().find(|b| (b.window, b.local) == (a.window, a.local)).map(|b| a.v.iter().zip(&b.v).map(|(x, y)| x * y).sum())).collect();
        println!("likeness of the two ways (cosine): lowest {:.4}, mean {:.4}", cos.iter().copied().fold(1f32, f32::min), cos.iter().sum::<f32>() / cos.len().max(1) as f32);
    }
    // the spread of the distances, to judge the limit of 0.5
    let mut d: Vec<f32> = Vec::new();
    for (i, a) in shared.iter().enumerate() {
        d.extend(shared[i + 1..].iter().map(|b| 1.0 - a.v.iter().zip(&b.v).map(|(x, y)| x * y).sum::<f32>()));
    }
    d.sort_by(f32::total_cmp);
    if !d.is_empty() {
        let q: Vec<String> = [0, 25, 50, 75, 100].iter().map(|p| format!("{p}%: {:.3}", d[(d.len() - 1) * p / 100])).collect();
        println!("distances between vectors: {}", q.join("  "));
    }
    for threshold in [0.4f32, 0.5, 0.6, 0.7, 0.8] {
        let turns = turns::build(&windows, &assign(&shared, windows.len(), None, threshold), audio.len());
        println!("limit {threshold}: {} people, {} turns", turns.iter().map(|t| t.speaker + 1).max().unwrap_or(0), turns.len());
    }
    let t = Instant::now();
    let turns = diarize(&seg, &emb, &audio, &Options::default(), &cancel).expect("diarize");
    println!("the whole path: {:.2} s for {secs:.1} s of audio", t.elapsed().as_secs_f64());
    for t in &turns {
        println!("{:7.2} - {:7.2}  {}", t.start, t.end, label(t.speaker));
    }
    assert!(!turns.is_empty(), "no voice was found");
    if let Some(n) = env("BURITI_DIAR_PEOPLE").and_then(|v| v.parse::<usize>().ok()) {
        assert_eq!(turns.iter().map(|t| t.speaker + 1).max(), Some(n), "the number of people");
    }
}
