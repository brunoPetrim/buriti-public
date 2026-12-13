//! D142: EmbeddingGemma and BGE-M3 through the package llama-server. The server is a fake on loopback; the real models
//! are measured by the ignored test at the end (and by the corpus script of D142).

use std::path::Path;

use serde_json::{json, Value};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use super::{
    embedders,
    llama_embed::{self, Backend, Server},
    prompts::{self, Family},
    store::{self, Progress, VecModel},
    walk::{self, Kind, Limits},
};

// ------------------------------------------------------------------ prompts (from the model cards)

#[test]
fn each_family_gets_the_prompt_of_its_model_card() {
    assert_eq!(prompts::family("embeddinggemma-300M-Q8_0.gguf"), Family::EmbeddingGemma);
    assert_eq!(prompts::family("bge-m3-q8_0.gguf"), Family::BgeM3);
    assert_eq!(prompts::family("Qwen3-Embedding-0.6B-Q8_0.gguf"), Family::Qwen3Embedding);
    assert_eq!(prompts::family("anything.gguf"), Family::Other);
    let g = "embeddinggemma-300M-Q8_0.gguf";
    assert_eq!(prompts::query_input(g, "where is it?"), "task: search result | query: where is it?");
    assert_eq!(prompts::document_input(g, "notes/a.md", "The text."), "title: notes/a.md | text: The text.");
    // BGE-M3 wants nothing around the question; the passage keeps the form of D104
    assert_eq!(prompts::query_input("bge-m3-q8_0.gguf", "where is it?"), "where is it?");
    assert_eq!(prompts::document_input("bge-m3-q8_0.gguf", "a.md", "The text."), "a.md\nThe text.");
    // indexes made before D142 stay valid: the form of Qwen3-Embedding did not change
    assert_eq!(prompts::document_input("Qwen3-Embedding-0.6B-Q8_0.gguf", "a.md", "The text."), "a.md\nThe text.");
    assert!(prompts::query_input("Qwen3-Embedding-0.6B-Q8_0.gguf", "q").starts_with("Instruct: "));
    // a file name with a line break cannot break the title line
    assert_eq!(prompts::document_input(g, "a\nb.md", "x"), "title: a b.md | text: x");
}

// ------------------------------------------------------------------ which model, which engine

fn gguf_arch(arch: &str) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    let key = "general.architecture";
    out.extend_from_slice(&(key.len() as u64).to_le_bytes());
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    out.extend_from_slice(arch.as_bytes());
    out
}

struct Tmp(std::path::PathBuf);
impl Tmp {
    fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("buriti-embed-{tag}-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn the_engine_follows_the_architecture_and_unknown_ones_are_refused() {
    let t = Tmp::new("arch");
    let mut got = Vec::new();
    for arch in ["qwen3", "bert", "gemma-embedding", "nomic-bert", "mamba"] {
        let p = t.0.join(format!("{arch}.gguf"));
        std::fs::write(&p, gguf_arch(arch)).unwrap();
        got.push((arch, llama_embed::backend(&p)));
    }
    assert_eq!(
        got,
        [("qwen3", Some(Backend::Own)), ("bert", Some(Backend::Llama)), ("gemma-embedding", Some(Backend::Llama)), ("nomic-bert", Some(Backend::Llama)), ("mamba", None)]
    );
    assert_eq!(llama_embed::backend(&t.0.join("missing.gguf")), None);
    std::fs::write(t.0.join("junk.gguf"), b"not a model at all").unwrap();
    assert_eq!(llama_embed::backend(&t.0.join("junk.gguf")), None);
}

#[test]
fn the_recommendation_follows_the_memory_and_never_needs_an_engine_that_is_missing() {
    // without the llama.cpp package only the own-engine model can run
    assert_eq!(embedders::recommend(2048, false), embedders::QWEN3);
    assert_eq!(embedders::recommend(64 * 1024, false), embedders::QWEN3);
    // small memory: the 334 MB model; roomy memory: the one measured best (D142)
    assert_eq!(embedders::recommend(4096, true), embedders::GEMMA);
    assert_eq!(embedders::recommend(embedders::SMALL_RAM_MB - 1, true), embedders::GEMMA);
    assert_eq!(embedders::recommend(embedders::SMALL_RAM_MB, true), embedders::LARGE_RAM_PICK);
    // every id it can answer is a catalog embedding model
    for id in [embedders::QWEN3, embedders::GEMMA, embedders::BGE] {
        assert!(embedders::entries().any(|e| e.id == id), "{id}");
    }
}

#[test]
fn the_default_file_is_the_recommended_one_if_installed_else_any_that_can_run() {
    let t = Tmp::new("default");
    let touch = |f: &str| std::fs::write(t.0.join(f), b"x").unwrap();
    let default = |ram, ready| embedders::default_file(&t.0, ram, ready);
    assert_eq!(default(8192, true), None, "nothing installed");
    touch("embeddinggemma-300M-Q8_0.gguf");
    assert_eq!(default(8192, true).as_deref(), Some("embeddinggemma-300M-Q8_0.gguf"));
    // D240: EmbeddingGemma runs in the own engine (experimental), so it is offered even without the llama.cpp package; no embedding
    // model needs llama.cpp any more, so nothing is hidden when the package is missing
    assert_eq!(default(8192, false).as_deref(), Some("embeddinggemma-300M-Q8_0.gguf"), "the own engine can run it");
    touch("Qwen3-Embedding-0.6B-Q8_0.gguf");
    assert_eq!(default(4096, true).as_deref(), Some("embeddinggemma-300M-Q8_0.gguf"), "small memory");
    assert_eq!(default(8192, false).as_deref(), Some("Qwen3-Embedding-0.6B-Q8_0.gguf"));
    let big = default(64 * 1024, true).unwrap();
    assert!(big == "Qwen3-Embedding-0.6B-Q8_0.gguf" || big == "bge-m3-q8_0.gguf" || big == "embeddinggemma-300M-Q8_0.gguf");
}

#[test]
fn the_server_is_a_second_embedding_process_on_loopback_that_leaves_the_chat_alone() {
    let a: Vec<String> = llama_embed::args(Path::new("m.gguf"), 4242, 3).iter().map(|s| s.to_string_lossy().to_string()).collect();
    let line = a.join(" ");
    assert!(line.starts_with("--host 127.0.0.1 --port 4242 -m m.gguf --embedding "), "{line}");
    assert!(line.contains("-np 1") && line.contains("-ngl 0") && line.contains("-t 3") && line.contains("-c 2048 -b 2048 -ub 2048"), "{line}");
    assert!(!line.contains("--pooling"), "the pooling comes from the GGUF: {line}");
}

// ------------------------------------------------------------------ a fake llama-server

/// Answers `/health` and `/v1/embeddings` like llama-server. `mode`: "ok", "reversed" (the data in another order, with
/// `index`), "short" (one vector missing), "error" (400), "mixed" (a vector of another size). Each vector is
/// `[len(text), count of 'a', 1, 0]` so the order and the text sent can be checked. Returns the port and the texts received.
async fn fake_server(mode: &'static str) -> (u16, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let l = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            let seen = seen2.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 8192];
                let (head_end, len) = loop {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                        let len = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                        break (p + 4, len);
                    }
                };
                while buf.len() < head_end + len {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let first = String::from_utf8_lossy(&buf[..head_end]).lines().next().unwrap_or("").to_string();
                let (status, body) = if first.contains("/health") {
                    ("200 OK", json!({ "status": "ok" }))
                } else {
                    let req: Value = serde_json::from_slice(&buf[head_end..head_end + len]).unwrap_or(Value::Null);
                    let texts: Vec<String> = req["input"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
                    seen.lock().unwrap().extend(texts.iter().cloned());
                    let mut data: Vec<Value> = texts
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let mut v = vec![t.len() as f64, t.matches('a').count() as f64, 1.0, 0.0];
                            if mode == "mixed" && i == 1 {
                                v.push(5.0);
                            }
                            json!({ "object": "embedding", "index": i, "embedding": v })
                        })
                        .collect();
                    match mode {
                        "reversed" => data.reverse(),
                        "short" => {
                            data.pop();
                        }
                        _ => {}
                    }
                    if mode == "error" {
                        ("400 Bad Request", json!({ "error": { "message": "input is too large to process" } }))
                    } else {
                        ("200 OK", json!({ "object": "list", "data": data }))
                    }
                };
                let b = body.to_string();
                let _ = s.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes()).await;
            });
        }
    });
    (port, seen)
}

fn unit(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[tokio::test]
async fn vectors_come_back_in_the_order_of_the_texts_and_normalized() {
    let (port, seen) = fake_server("reversed").await;
    let s = Server::connect(port);
    let texts: Vec<String> = ["a", "banana", "xx"].iter().map(|t| t.to_string()).collect();
    let out = s.embed(&texts).await.unwrap();
    assert_eq!(out.len(), 3);
    for v in &out {
        assert!((unit(v) - 1.0).abs() < 1e-5, "normalized");
    }
    // the vector is [length, count of a, 1, 0] before normalizing, so component 0 over component 2 is the length of
    // the text it belongs to: 1, 6 and 2, the order of the texts and not of the answer
    let lengths: Vec<f32> = out.iter().map(|v| (v[0] / v[2]).round()).collect();
    assert_eq!(lengths, [1.0, 6.0, 2.0]);
    assert_eq!(*seen.lock().unwrap(), texts);
}

#[tokio::test]
async fn a_wrong_answer_of_the_server_is_an_error_not_a_bad_index() {
    for (mode, needle) in [("short", "returned 1 vectors for 2"), ("error", "input is too large"), ("mixed", "different sizes")] {
        let (port, _) = fake_server(mode).await;
        let e = Server::connect(port).embed(&["x".into(), "y".into()]).await.unwrap_err();
        assert!(e.contains(needle), "{mode}: {e}");
    }
    // nothing listens: a clear error, no hang
    let dead = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = dead.local_addr().unwrap().port();
    drop(dead);
    assert!(Server::connect(port).embed(&["x".into()]).await.unwrap_err().contains("did not answer"));
    assert!(llama_embed::parse_vectors(&json!({ "data": [{ "index": 0, "embedding": [] }] }), 1).is_err(), "empty vector");
    assert!(llama_embed::parse_vectors(&json!({ "nodata": 1 }), 1).is_err());
}

// ------------------------------------------------------------------ the index records and keeps its embedder

/// A model that behaves like EmbeddingGemma at the store: its own document form, its own vector size.
struct Gemmaish {
    name: &'static str,
    dim: usize,
    seen: Vec<String>,
}

impl VecModel for Gemmaish {
    fn name(&self) -> &str {
        self.name
    }
    fn size(&self) -> u64 {
        9
    }
    fn document_input(&self, rel: &str, passage: &str) -> String {
        prompts::document_input(self.name, rel, passage)
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        self.seen.extend(texts.iter().cloned());
        Ok(texts.iter().map(|t| (0..self.dim).map(|i| if i == t.len() % self.dim { 1.0 } else { 0.0 }).collect()).collect())
    }
}

fn build(path: &str, old: Option<&store::Index>, model: &mut dyn VecModel) -> store::Index {
    let walk = walk::walk(path, &[], Limits::default()).unwrap();
    let input = store::BuildInput { id: "0123456789abcdef".into(), path: path.into(), walk, old, words_only: false, verify: false };
    store::build(input, Some(model), &|_: &[u8], _: Kind| Err("no reader".to_string()), &Progress::default()).unwrap()
}

#[test]
fn passages_reach_the_model_in_the_form_it_expects_and_vectors_of_two_models_never_mix() {
    let t = Tmp::new("index");
    std::fs::write(t.0.join("kitchen.txt"), "To bake the loaf, mix flour and water.\n").unwrap();
    std::fs::write(t.0.join("river.txt"), "The river is wide.\n").unwrap();
    let path = t.0.canonicalize().unwrap().to_string_lossy().trim_start_matches(r"\\?\").to_string();

    let mut gemma = Gemmaish { name: "embeddinggemma-300M-Q8_0.gguf", dim: 8, seen: Vec::new() };
    let a = build(&path, None, &mut gemma);
    assert!(gemma.seen.iter().all(|s| s.starts_with("title: ") && s.contains(" | text: ")), "{:?}", gemma.seen);
    assert!(gemma.seen.iter().any(|s| s.starts_with("title: kitchen.txt | text: To bake")));
    assert_eq!((a.meta.model.as_deref(), a.meta.dim, a.meta.without_vector), (Some("embeddinggemma-300M-Q8_0.gguf"), 8, 0));

    // the same model again: nothing is embedded (the vectors are reused)
    let mut again = Gemmaish { name: "embeddinggemma-300M-Q8_0.gguf", dim: 8, seen: Vec::new() };
    let same = build(&path, Some(&a), &mut again);
    assert!(again.seen.is_empty());
    assert_eq!(same.vectors, a.vectors);

    // another model with another vector size: every passage is embedded again, none of the old vectors survives
    let mut bge = Gemmaish { name: "bge-m3-q8_0.gguf", dim: 16, seen: Vec::new() };
    let b = build(&path, Some(&a), &mut bge);
    assert_eq!(bge.seen.len(), b.passages.len(), "all of them again");
    assert!(bge.seen.iter().all(|s| !s.starts_with("title: ")), "BGE-M3 does not get the Gemma form");
    assert_eq!((b.meta.model.as_deref(), b.meta.dim), (Some("bge-m3-q8_0.gguf"), 16));
    assert_eq!(b.vectors.len(), b.passages.len() * 16);
    // a vector of the wrong size is never used to rank (the query path says "model_mismatch")
    let wrong = [1.0f32; 8];
    assert_eq!(store::rank(&b, "river", Some(&wrong[..]), store::How::Both), store::rank(&b, "river", None, store::How::Words));
}

// ------------------------------------------------------------------ measurement (real models, the package llama-server)

/// `BURITI_TEST_ENGINE=<llama-server.exe> BURITI_TEST_EMBED_GGUF=<embeddinggemma or bge-m3 gguf> cargo test llama_embed_real -- --ignored --nocapture`
/// Starts the package llama-server on loopback with the model, embeds a translation pair and an unrelated sentence.
#[tokio::test]
#[ignore]
async fn llama_embed_real_model_answers_with_meaning() {
    let (Some(bin), Some(model)) = (std::env::var_os("BURITI_TEST_ENGINE"), std::env::var_os("BURITI_TEST_EMBED_GGUF")) else { return };
    let (bin, model) = (std::path::PathBuf::from(bin), std::path::PathBuf::from(model));
    let log = std::env::temp_dir().join("buriti-embed-real.log");
    let name = model.file_name().unwrap().to_string_lossy().to_string();
    let q = prompts::query_input(&name, "Where does the river Tapajos join the Amazon?");
    let docs = [
        prompts::document_input(&name, "rivers.md", "The Tapajos joins the Amazon at Santarem."),
        prompts::document_input(&name, "kitchen.txt", "Mix flour and water and heat the oven to 220 degrees."),
    ];
    let mut inputs = vec![q];
    inputs.extend(docs);
    let out = llama_embed::run(&bin, &model, &log, &inputs, false).await.unwrap();
    let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let (near, far) = (cos(&out[0], &out[1]), cos(&out[0], &out[2]));
    println!("{name}: dim {}, cosine to the right passage {near:.3}, to the unrelated one {far:.3}", out[0].len());
    assert!(near > far);
}
