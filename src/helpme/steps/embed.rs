//! The embedding models that are installed: the vector of three fixed texts, twice, and a hash of the numbers. There is no recorded
//! reference yet (none can be made without running a model), so the step judges what it can on its own (well formed vectors, the same
//! answer twice, the close pair closer than the unrelated one) and writes the hash and the two similarities in the report, to be
//! compared between machines. Nothing is downloaded: only the models already in the folder.

use std::path::Path;

use super::{clip, is_stop, machine, Ctx, STOPPED};
use crate::{
    catalog::{self, CatalogEntry},
    embeddings::{EmbedJob, EmbedModel},
    helpme::{golden, plan::DOWNLOAD_HARD_MAX_BYTES, report::Status},
};

/// A text, one that says nearly the same, and an unrelated one (English: the smallest embedders know no other language).
pub const TEXTS: [&str; 3] = ["A cat is sleeping on the sofa.", "A kitten is taking a nap on the couch.", "The stock market fell sharply this morning."];

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A29_EMBED").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// The installed catalog models that make embeddings in the own engine (rerankers score pairs, they have no vectors).
pub fn installed(models: &Path) -> Vec<&'static CatalogEntry> {
    catalog::CATALOG.iter().filter(|e| e.embedding && !e.decision && !e.translation && (!e.rerank || plant(4)) && e.native && e.size <= DOWNLOAD_HARD_MAX_BYTES && catalog::is_installed(models, e)).collect()
}

/// The first 8 hex digits of the SHA-256 of the vectors, bit for bit (little endian, with their lengths).
pub fn vector_hash(vectors: &[Vec<f32>]) -> String {
    let mut bytes = vec![];
    for v in vectors {
        bytes.extend((v.len() as u32).to_le_bytes());
        if !plant(1) {
            v.iter().for_each(|x| bytes.extend(x.to_le_bytes()));
        }
    }
    golden::key_of(&bytes)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// `(status, name, detail)` of the three checks. `first` and `second` are the vectors of `TEXTS` from two passes.
pub fn judge(first: &[Vec<f32>], second: &[Vec<f32>]) -> Vec<(Status, &'static str, String)> {
    let dim = first.first().map_or(0, Vec::len);
    let unit = |v: &Vec<f32>| v.len() == dim && v.iter().all(|x| x.is_finite()) && (plant(5) || (v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt() - 1.0).abs() < 1e-3);
    if first.len() != TEXTS.len() || dim == 0 || !first.iter().all(unit) {
        return vec![(Status::Fail, "vectors", "the vectors are missing, of different sizes, not finite or not of length 1".to_string())];
    }
    let bits = |v: &[Vec<f32>]| v.iter().map(|r| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>();
    let same = plant(2) || bits(first) == bits(second);
    let (near, far) = (cosine(&first[0], &first[1]), cosine(&first[0], &first[2]));
    let ordered = plant(3) || near > far;
    vec![
        (Status::Pass, "vectors", format!("{} vectors of {dim} numbers, length 1", first.len())),
        if same { (Status::Pass, "repeat", "the same texts gave identical vectors twice".to_string()) } else { (Status::Fail, "repeat", "the same texts gave two different vectors".to_string()) },
        (if ordered { Status::Pass } else { Status::Finding }, "meaning", format!("similarity of the two close texts {near:.4}, of the unrelated one {far:.4}")),
    ]
}

/// Free memory the step asks for (MB): an estimate from the file size.
fn need_mb(size: u64) -> u64 {
    size / 1_048_576 * 2 + 300
}

pub async fn run(ctx: &Ctx, list: &[&'static CatalogEntry]) {
    let j = &ctx.job;
    for &e in list {
        if j.stopped() {
            return;
        }
        let g = Some(e.name);
        j.step("embed", &format!("Embedding model {}: vector hash", e.name));
        let free = machine::basic(&ctx.st).ram_free_mb;
        if free < need_mb(e.size) {
            j.item("embed", Status::Skipped, "load", &format!("not enough free memory ({free} MB available, about {} MB needed)", need_mb(e.size)), g);
            j.model_state(e.name, "skipped", "");
            j.tick();
            continue;
        }
        j.model_state(e.name, "testing", "");
        crate::embeddings::drop_resident(); // never two copies of an embedding model
        let path = ctx.st.paths.models.join(e.file);
        let job = j.clone();
        // the stop is read before every text, so the handle is simply awaited
        let res = tokio::task::spawn_blocking(move || {
            crate::embeddings::check_embedder_file(&path)?;
            let model = EmbedModel::load(&path, false)?;
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
            let pass = || -> Result<(Vec<Vec<f32>>, &'static str), String> {
                let (mut vectors, mut pooling) = (vec![], "");
                for t in TEXTS {
                    if job.stopped() {
                        return Err(STOPPED.to_string());
                    }
                    let one = EmbedJob { inputs: vec![t.to_string()], normalize: true, dimensions: None, max_tokens: 512, kv_budget_bytes: 96 << 20 };
                    let out = pool.install(|| model.embed(&one))?;
                    pooling = out.pooling.name();
                    vectors.extend(out.vectors);
                }
                Ok((vectors, pooling))
            };
            let first = pass()?;
            Ok::<_, String>((first, pass()?.0))
        })
        .await
        .unwrap_or_else(|_| Err("the embedding model stopped unexpectedly".to_string()));
        match res {
            Err(err) if is_stop(&err) => j.model_state(e.name, "stopped", ""),
            Err(err) => {
                j.item("embed", Status::Fail, "load", &clip(&crate::errcode::english(&err), 240), g);
                j.model_state(e.name, "failed", "");
            }
            Ok(((first, pooling), second)) => {
                for (status, name, detail) in judge(&first, &second) {
                    j.item("embed", status, name, &detail, g);
                }
                j.line("embed", &format!("{}: vector hash {} (pooling {pooling}, {}-{}; no recorded reference, the hash is only recorded)", e.name, vector_hash(&first), std::env::consts::OS, std::env::consts::ARCH));
                j.model_state(e.name, "done", "");
            }
        }
        j.tick();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(a: f32, b: f32) -> Vec<f32> {
        let n = (a * a + b * b).sqrt();
        vec![a / n, b / n]
    }

    fn good() -> Vec<Vec<f32>> {
        vec![unit(1.0, 0.0), unit(1.0, 0.2), unit(0.0, 1.0)]
    }

    fn status<'a>(r: &'a [(Status, &'static str, String)], name: &str) -> &'a Status {
        &r.iter().find(|x| x.1 == name).expect(name).0
    }

    // Planted bugs `BURITI_PLANT_A29_EMBED`: 1 the hash ignores the numbers; 2 the repeat is not compared; 3 the meaning is not
    // compared; 4 rerankers are listed; 5 the length of the vectors is not checked.
    #[test]
    fn the_hash_follows_every_number() {
        let mut other = good();
        other[2][1] = f32::from_bits(other[2][1].to_bits() - 1);
        assert_eq!(vector_hash(&good()), vector_hash(&good()));
        assert_ne!(vector_hash(&good()), vector_hash(&other));
        assert_eq!(vector_hash(&good()).len(), 8);
    }

    #[test]
    fn good_vectors_pass_without_a_recorded_reference() {
        let r = judge(&good(), &good());
        assert_eq!(r.len(), 3);
        assert!(r.iter().all(|x| matches!(x.0, Status::Pass)), "{}", r.iter().map(|x| x.2.clone()).collect::<Vec<_>>().join("; "));
    }

    #[test]
    fn a_second_pass_that_differs_fails() {
        let mut other = good();
        other[0] = unit(1.0, 0.001);
        assert!(matches!(status(&judge(&good(), &other), "repeat"), Status::Fail));
    }

    #[test]
    fn an_unrelated_text_closer_than_the_close_one_is_a_finding() {
        let v = vec![unit(1.0, 0.0), unit(0.0, 1.0), unit(1.0, 0.1)];
        assert!(matches!(status(&judge(&v, &v), "meaning"), Status::Finding));
    }

    #[test]
    fn vectors_that_are_not_of_length_one_fail() {
        let v = vec![vec![2.0, 0.0], unit(1.0, 0.2), unit(0.0, 1.0)];
        assert!(matches!(status(&judge(&v, &v), "vectors"), Status::Fail));
    }

    #[test]
    fn only_installed_own_engine_embedders_are_listed() {
        let dir = std::env::temp_dir().join(format!("buriti-embed-step-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for e in catalog::CATALOG.iter().filter(|e| e.embedding) {
            std::fs::write(dir.join(e.file), b"x").unwrap();
        }
        let got = installed(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(catalog::CATALOG.iter().any(|e| e.rerank && e.native), "the test needs a reranker to leave out");
        assert!(!got.is_empty());
        assert!(got.iter().all(|e| e.embedding && e.native && !e.rerank));
    }
}
