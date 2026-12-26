//! Measurement harness for the "do not add weak passages" question (D223, negative result): how well do the scores of the first
//! stage separate questions that the documents answer from questions they do not? Only an ignored measurement and a check of its
//! word-share helper; nothing here changes the product. See `DECISION-DRAFT.md` of the n3 round and `tools/search-gate.js`.

use std::path::PathBuf;

use super::{
    store::{self, How, Index, Progress, VecModel},
    walk::{self, Kind, Limits},
};

fn no_doc(_: &[u8], _: Kind) -> Result<String, String> {
    Err("no document reader here".into())
}

fn build_at(path: &str, model: Option<&mut dyn VecModel>) -> Result<Index, String> {
    let walk = walk::walk(path, &[], Limits::default())?;
    let input = store::BuildInput { id: "0123456789abcdef".into(), path: path.into(), walk, old: None, words_only: false, verify: false };
    store::build(input, model, &no_doc, &Progress::default())
}

/// For each passage, the idf weight of the question's words that it contains divided by the weight of all of them (words that are
/// nowhere in the index count in the total, common words weigh almost nothing).
fn coverage(index: &Index, question: &str) -> Vec<f32> {
    let mut q = store::words(question);
    q.sort();
    q.dedup();
    let n = index.passages.len();
    let mut seen = vec![vec![false; q.len()]; n];
    let mut df = vec![0usize; q.len()];
    for (i, p) in index.passages.iter().enumerate() {
        let rel = index.files.get(p.file as usize).map_or("", |f| f.rel.as_str());
        for w in store::words(rel).into_iter().chain(store::words(&p.text)) {
            if let Ok(j) = q.binary_search(&w) {
                if !seen[i][j] {
                    seen[i][j] = true;
                    df[j] += 1;
                }
            }
        }
    }
    let idf: Vec<f32> = df.iter().map(|&d| (1.0 + (n as f32 - d as f32 + 0.5) / (d as f32 + 0.5)).ln()).collect();
    let total: f32 = idf.iter().sum();
    (0..n).map(|i| if total <= 0.0 { 0.0 } else { (0..q.len()).filter(|&j| seen[i][j]).map(|j| idf[j]).sum::<f32>() / total }).collect()
}

/// z-score of the best finite value (distance from the mean in standard deviations).
fn best_z(v: &[f32]) -> f32 {
    let f: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    let m = f.iter().sum::<f32>() / f.len() as f32;
    let std = (f.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / f.len() as f32).sqrt();
    (f.iter().copied().fold(f32::MIN, f32::max) - m) / std
}

#[test]
fn word_share_gives_no_weight_to_words_every_passage_has() {
    let d = std::env::temp_dir().join(format!("buriti-relevance-{}", crate::history::HistoryStore::new_id()));
    std::fs::create_dir_all(&d).unwrap();
    for (n, t) in [("a.txt", "the river Tapajos is clear and the water is cold"), ("b.txt", "the bread needs flour and the oven is hot"), ("c.txt", "the motor needs oil and the code is ZX-81")] {
        std::fs::write(d.join(n), t).unwrap();
    }
    let ix = build_at(d.canonicalize().unwrap().to_string_lossy().trim_start_matches(r"\\?\"), None).unwrap();
    let best = |v: Vec<f32>| v.into_iter().fold(0.0f32, f32::max);
    assert!(best(coverage(&ix, "what is the")) < 0.4);
    assert!((best(coverage(&ix, "Tapajos")) - 1.0).abs() < 1e-6);
    assert!(best_z(&[0.1, 0.1, 0.1, 0.9]) > 1.5);
    let _ = std::fs::remove_dir_all(&d);
}

/// One question over one corpus with one embedding model.
struct Rec {
    corpus: String,
    model: String,
    q: String,
    related: bool,
    /// best word share, z-score of the best cosine, and the best reranker score when a reranker ran
    cov: f32,
    z: f32,
    rr: Option<f32>,
}

/// `BURITI_N3_ROOT=<folder with one sub folder per corpus> BURITI_N3_QUESTIONS=<json {corpus: [{q, answers[], related}]}>`
/// `BURITI_N3_MODELS=<embedding .gguf;...>` (optional `BURITI_N3_RERANK=<reranker .gguf>`, only if it runs in the own engine):
/// `cargo test --bin buriti measure_relevance -- --ignored --nocapture`
/// Prints one line per question (`R` related, `U` unrelated) and a sweep of the whole-query gate "pass if best z >= Z or best word
/// share >= C": related questions that still get documents, unrelated ones that get none.
#[test]
#[ignore = "measurement: needs real embedding models and public documents"]
fn measure_relevance() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let root = PathBuf::from(env("BURITI_N3_ROOT"));
    let questions: serde_json::Value = serde_json::from_slice(&std::fs::read(env("BURITI_N3_QUESTIONS")).unwrap()).unwrap();
    let models: Vec<PathBuf> = env("BURITI_N3_MODELS").split(';').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    let reranker = std::env::var("BURITI_N3_RERANK").ok().map(PathBuf::from);
    let (ram_total_mb, ram_available_mb) = crate::embeddings::measure_ram();
    let plan_for = |bytes: u64| crate::embeddings::plan(&crate::embeddings::PlanInput { ram_total_mb, ram_available_mb, vram_mb: None, chat_on_gpu: false, chat_bytes: 0, embed_bytes: Some(bytes) });
    let mut recs: Vec<Rec> = Vec::new();
    // ROADMAP 45: with BURITI_N3_DUMP=<file> the best passages of every question are written as JSON, so that a reranker behind
    // llama-server (which this test cannot start) can score them. `answer` = the passage holds one of the expected strings.
    let dump = std::env::var("BURITI_N3_DUMP").ok();
    let mut dumped: Vec<serde_json::Value> = Vec::new();
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    for mp in &models {
        let file = super::EmbedFile { name: mp.file_name().unwrap().to_string_lossy().into_owned(), size: std::fs::metadata(mp).unwrap().len(), path: mp.clone(), backend: super::Backend::Own };
        let mut model = super::ModelVec { file: file.clone(), plan: plan_for(file.size), loaded: None, llama: None };
        println!("== model {}", file.name);
        for (corpus, qs) in questions.as_object().unwrap() {
            let t0 = std::time::Instant::now();
            let ix = build_at(&root.join(corpus).to_string_lossy(), Some(&mut model)).unwrap();
            println!("corpus {corpus}: {} passages indexed in {:.1}s", ix.passages.len(), t0.elapsed().as_secs_f32());
            for q in qs.as_array().unwrap() {
                let question = q["q"].as_str().unwrap();
                let v = model.embed(vec![super::question_input(&file.name, question)]).unwrap().remove(0);
                let cos = store::meaning_scores(&ix, &v).unwrap();
                let rr = reranker.as_ref().and_then(|rp| {
                    let backend = crate::rerank::classify(rp).ok().filter(|b| *b == crate::rerank::Backend::Own)?;
                    let ranked = store::rank(&ix, question, Some(&v), How::Both);
                    let limit = std::env::var("BURITI_N3_TOP").ok().and_then(|v| v.parse().ok()).unwrap_or(super::rerank_stage::TOP);
                    let top = ranked.len().min(limit);
                    let texts: Vec<String> = ranked[..top].iter().map(|&i| ix.passages[i].text.chars().take(3_000).collect()).collect();
                    let sc = crate::rerank::Scorer { models: PathBuf::new(), llama_bin: PathBuf::new(), llama_log: PathBuf::new() };
                    let rsize = std::fs::metadata(rp).map(|m| m.len()).unwrap_or(0);
                    let (s, _) = rt.block_on(crate::rerank::score(&sc, backend, rp, question, &texts, None, false, plan_for(rsize).limits())).ok()?;
                    // ROADMAP 29: the decision of the product on these scores, one line per question (a stopped run keeps its results)
                    let answers: Vec<String> = q["answers"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).map(str::to_lowercase).collect()).unwrap_or_default();
                    let has: Vec<bool> = texts.iter().map(|t| answers.iter().any(|a| t.to_lowercase().contains(a))).collect();
                    let cut = super::rerank_cut::decide_probs(&s);
                    let kept = |want: bool| (0..top).filter(|&i| cut.keep[i] && has[i] == want).count();
                    println!(
                        "CUT {} {corpus} read={top} kept={} answers={} answers_kept={} scores={} q={question}",
                        if q["related"].as_bool().unwrap() { "R" } else { "U" },
                        top - cut.dropped,
                        has.iter().filter(|&&h| h).count(),
                        kept(true),
                        s.iter().zip(&has).map(|(x, h)| format!("{x:.4}{}", if *h { "*" } else { "" })).collect::<Vec<_>>().join(",")
                    );
                    Some(s.into_iter().fold(f32::MIN, f32::max))
                });
                let cov = coverage(&ix, question).into_iter().fold(0.0f32, f32::max);
                if dump.is_some() {
                    let answers: Vec<String> = q["answers"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).map(str::to_lowercase).collect()).unwrap_or_default();
                    let passages: Vec<serde_json::Value> = store::rank(&ix, question, Some(&v), How::Both)
                        .iter()
                        .take(8)
                        .map(|&i| {
                            let text: String = ix.passages[i].text.chars().take(3_000).collect();
                            let low = text.to_lowercase();
                            serde_json::json!({ "text": text, "cos": cos[i], "answer": answers.iter().any(|a| low.contains(a)) })
                        })
                        .collect();
                    dumped.push(serde_json::json!({ "corpus": corpus, "model": file.name, "q": question, "related": q["related"], "cov": cov, "passages": passages }));
                }
                recs.push(Rec { corpus: corpus.clone(), model: file.name.clone(), q: question.to_string(), related: q["related"].as_bool().unwrap(), cov, z: best_z(&cos), rr });
            }
        }
        model.loaded = None;
    }
    if let Some(p) = &dump {
        std::fs::write(p, serde_json::to_string(&dumped).unwrap()).unwrap();
        println!("dumped {} questions to {p}", dumped.len());
    }
    for r in &recs {
        println!("{} {:10} {:34} {:60.60} cov best {:.2} z best {:.2} rr best {}", if r.related { "R" } else { "U" }, r.corpus, r.model, r.q, r.cov, r.z, r.rr.map_or("-".into(), |x| format!("{x:.3}")));
    }
    let names: Vec<String> = { let mut m: Vec<String> = recs.iter().map(|r| r.model.clone()).collect(); m.sort(); m.dedup(); m };
    for m in &names {
        println!("\n== gate sweep, model {m}: related that still get documents / unrelated that get none");
        let rs: Vec<&Rec> = recs.iter().filter(|r| &r.model == m).collect();
        let (nr, nu) = (rs.iter().filter(|r| r.related).count(), rs.iter().filter(|r| !r.related).count());
        for z in [1.5, 2.0, 2.5, 3.0, f32::INFINITY] {
            for c in [0.2, 0.25, 0.3, 0.4, f32::INFINITY] {
                let pass = |r: &Rec| r.z >= z || r.cov >= c;
                println!("Z {z:.1} C {c:.2}: related pass {}/{nr}, unrelated blocked {}/{nu}", rs.iter().filter(|r| r.related && pass(r)).count(), rs.iter().filter(|r| !r.related && !pass(r)).count());
            }
        }
    }
}
