//! `logprobs` (D91) with a real model: what `run` reports must be the log-softmax of the very logits `dump_logits` prints,
//! at every step, whatever the sampler, the penalties or the grammar did, and its bytes and offsets must rebuild the text.
//! Ignored (needs a model): `BURITI_TEST_MODEL=... cargo test logprobs_real -- --ignored --nocapture`.

use super::*;
use serde_json::Value;

fn load() -> Model {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    Model::load(std::path::Path::new(&path)).expect("load model")
}

fn prompt_ids(m: &Model, text: &str) -> Vec<u32> {
    // exactly as `dump_logits`
    let mut ids = m.tok.encode_plain(text);
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    ids
}

/// `dump_logits`' arithmetic: prefill in batches of 32 on a fresh session, log-softmax in f32 over the whole vocabulary.
fn dump_prefill(m: &Model, ids: &[u32]) -> Session {
    let mut s = m.new_session(512);
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
        i = end;
    }
    s
}

/// The same arithmetic as `dump_logits` (f32 sum over the whole vocabulary: good to ~1e-3).
fn dump_logprobs(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    logits.iter().map(|&l| l - lse).collect()
}

/// The same log-softmax summed in f64, written independently of `crate::logprobs`: the tight reference.
fn exact_logprobs(logits: &[f32]) -> Vec<f32> {
    let sum: f64 = logits.iter().map(|&l| (l as f64).exp()).sum();
    logits.iter().map(|&l| (l as f64 - sum.ln()) as f32).collect()
}

struct Out {
    text: String,
    /// the merged `logprobs` of all the chunks
    lp: Value,
    generated: Vec<u32>,
    finish: String,
}

fn go(m: &Model, ids: &[u32], max_new: usize, p: Sampling, stops: &[String], kind: Kind, constraint: Option<crate::grammar::Constraint>, gpu: Option<&Gpu>) -> Out {
    let mut sess = m.new_session(512);
    let (tx, mut rx) = mpsc::channel::<Bytes>(1024);
    run(m, &mut sess, ids.to_vec(), max_new, p, &Stops { texts: stops, ids: &[], suffix: None }, kind, &tx, None, gpu, constraint);
    drop(tx);
    let mut raw = String::new();
    while let Ok(b) = rx.try_recv() {
        raw.push_str(&String::from_utf8_lossy(&b));
    }
    let (mut text, mut lp, mut finish) = (String::new(), Value::Null, String::new());
    for line in raw.lines() {
        let Some(j) = line.strip_prefix("data: ") else { continue };
        let v: Value = serde_json::from_str(j).expect("chunk JSON");
        let c = &v["choices"][0];
        text.push_str(c["delta"]["content"].as_str().or_else(|| c["text"].as_str()).unwrap_or(""));
        crate::logprobs::merge(&mut lp, &c["logprobs"]);
        if let Some(f) = c["finish_reason"].as_str() {
            finish = f.to_string();
        }
    }
    Out { text, lp, generated: sess.tokens[ids.len()..].to_vec(), finish }
}

fn greedy(logprobs: Option<usize>) -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs }
}

fn entry_bytes(e: &Value) -> Vec<u8> {
    e["bytes"].as_array().expect("bytes").iter().map(|b| b.as_u64().unwrap() as u8).collect()
}

/// Every chat-shape entry against an independent replay (token by token) of the same tokens. Returns the largest difference.
fn check_chat(m: &Model, ids: &[u32], o: &Out, top_n: usize) -> f32 {
    let content = o.lp["content"].as_array().expect("content");
    assert_eq!(content.len(), o.generated.len(), "one entry per generated token");
    assert!(!content.is_empty());
    let mut s = dump_prefill(m, ids);
    let mut worst = 0.0f32;
    let mut not_the_first = 0;
    for (k, (&id, e)) in o.generated.iter().zip(content).enumerate() {
        let lp = exact_logprobs(&s.logits);
        let mut order: Vec<usize> = (0..lp.len()).collect();
        order.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]).then(a.cmp(&b)));
        let diff = (e["logprob"].as_f64().unwrap() as f32 - lp[id as usize]).abs();
        worst = worst.max(diff);
        assert!(diff < 2e-5, "step {k}: logprob {} but the logits give {}", e["logprob"], lp[id as usize]);
        assert_eq!(entry_bytes(e), m.tok.token_bytes(id), "step {k}: bytes of token {id}");
        let top = e["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), top_n);
        for (j, t) in top.iter().enumerate() {
            let want = order[j];
            let d = (t["logprob"].as_f64().unwrap() as f32 - lp[want]).abs();
            worst = worst.max(d);
            assert!(d < 2e-5, "step {k}, alternative {j}: {} but the logits give {}", t["logprob"], lp[want]);
            assert_eq!(entry_bytes(t), m.tok.token_bytes(want as u32), "step {k}, alternative {j}");
        }
        not_the_first += (order[0] != id as usize) as usize;
        let pos = s.tokens.len().max(ids.len() + k);
        m.forward(&mut s, id, pos, true);
    }
    eprintln!("  {} entries, largest difference {worst:.6}, sampled token not the likeliest in {not_the_first}", content.len());
    worst
}

const TEXTS: [&str; 3] = [
    "The capital of France is",
    "A ação não é só intenção: é decisão. Em japonês, 東京は日本の首都で",
    "Party emojis: 🎉🎊🥳🪅🎉🎊🥳🪅🎉🎊",
];

#[test]
#[ignore = "needs a model"]
fn logprobs_real_model_matches_the_logits_dump() {
    let m = load();
    let mut split = 0;
    for text in TEXTS {
        eprintln!("prompt {text:?}");
        let ids = prompt_ids(&m, text);
        // first step = literally the `dump_logits` computation
        let want = dump_logprobs(&dump_prefill(&m, &ids).logits);
        let o = go(&m, &ids, 24, greedy(Some(5)), &[], Kind::Chat, None, None);
        assert!(o.finish == "length" || o.finish == "stop", "{}", o.finish);
        let best = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b])).unwrap();
        assert_eq!(o.generated[0] as usize, best);
        let first = o.lp["content"][0]["logprob"].as_f64().unwrap() as f32;
        eprintln!("  dump_logits top-1 {best} {:.5}; reported {first:.5}", want[best]);
        assert!((first - want[best]).abs() < 2e-3, "differs from the logits dump");
        check_chat(&m, &ids, &o, 5);

        // the bytes of all entries are the generated text (an unfinished character at the very end has no text)
        let all: Vec<u8> = o.lp["content"].as_array().unwrap().iter().flat_map(entry_bytes).collect();
        let all_text = String::from_utf8_lossy(&all);
        let stripped = if m.tok.strips_first_space() { all_text.strip_prefix(' ').unwrap_or(&all_text) } else { &all_text };
        assert!(stripped.trim_end_matches('\u{FFFD}') == o.text.trim_end_matches('\u{FFFD}'), "bytes {stripped:?} text {:?}", o.text);
        split += o.generated.iter().filter(|&&t| std::str::from_utf8(&m.tok.token_bytes(t)).is_err()).count();

        // legacy shape: same values, offsets in characters of the returned text
        let l = go(&m, &ids, 24, greedy(Some(2)), &[], Kind::Text, None, None);
        assert_eq!(l.generated, o.generated);
        let offsets = l.lp["text_offset"].as_array().unwrap();
        assert_eq!(offsets.len(), l.generated.len());
        let mut at = 0usize; // bytes before the token
        for (k, &t) in l.generated.iter().enumerate() {
            let mut cut = at.min(l.text.len());
            while !l.text.is_char_boundary(cut) {
                cut -= 1;
            }
            // (SentencePiece in a raw completion keeps the first space, so bytes and text line up here)
            assert_eq!(offsets[k].as_u64().unwrap() as usize, l.text[..cut].chars().count(), "token {k} of {:?}", l.text);
            assert_eq!(l.lp["token_logprobs"][k], o.lp["content"][k]["logprob"]);
            at += m.tok.token_bytes(t).len();
        }
    }
    eprintln!("tokens that split a character: {split}");
    assert!(split > 0, "no generated token split a character: this run did not exercise that path");
}

#[test]
#[ignore = "needs a model"]
fn logprobs_real_model_ignores_sampler_penalties_and_grammar() {
    let m = load();
    let ids = prompt_ids(&m, "List the numbers: 1, 2, 3, 1, 2, 3, 1, 2,");
    let sampled = Sampling { temperature: 1.8, repeat_penalty: 1.8, presence_penalty: 1.5, seed: Some(11), ..greedy(Some(3)) };
    let o = go(&m, &ids, 16, sampled, &[], Kind::Chat, None, None);
    check_chat(&m, &ids, &o, 3);

    let trie = Arc::new(crate::grammar::TokenTrie::build(m.tok.vocab_size(), |id| m.tok.text_token_bytes(id)));
    let grammar = Arc::new(crate::jsonschema::grammar_json_object().unwrap());
    let c = crate::grammar::Constraint::new(grammar, trie, m.tok.eos.clone()).unwrap();
    let o = go(&m, &ids, 16, greedy(Some(3)), &[], Kind::Chat, Some(c), None);
    assert!(o.text.trim_start().starts_with('{'), "{:?}", o.text);
    check_chat(&m, &ids, &o, 3);
}

#[test]
#[ignore = "needs a model"]
fn logprobs_real_model_stop_and_off() {
    let m = load();
    let ids = prompt_ids(&m, "The capital of France is");
    // without logprobs there is no such key and nothing else changes
    let off = go(&m, &ids, 16, greedy(None), &[], Kind::Chat, None, None);
    assert!(off.lp.is_null());
    let on = go(&m, &ids, 16, greedy(Some(0)), &[], Kind::Chat, None, None);
    assert_eq!((&on.text, &on.generated, &on.finish), (&off.text, &off.generated, &off.finish), "logprobs must not change the output");
    assert!(on.lp["content"].as_array().unwrap().iter().all(|e| e["top_logprobs"] == serde_json::json!([])));
    // a stop text taken from the middle of the answer: the entries end with the token that holds the last byte sent
    let cut_at = off.text.char_indices().nth(off.text.chars().count() / 2).unwrap().0;
    let stop = off.text[cut_at..].chars().take(4).collect::<String>();
    let s = go(&m, &ids, 16, greedy(Some(1)), &[stop.clone()], Kind::Chat, None, None);
    assert_eq!(s.finish, "stop");
    let lens: Vec<usize> = s.lp["content"].as_array().unwrap().iter().map(|e| entry_bytes(e).len()).collect();
    let total: usize = lens.iter().sum();
    eprintln!("full {:?}, stop {stop:?}, text {:?}, entry bytes {total}", off.text, s.text);
    assert!(total >= s.text.len(), "every byte sent has an entry");
    assert!(total - lens.last().copied().unwrap_or(0) < s.text.len(), "no entry starts after the cut");
}

/// The GPU path fills the same logits buffer; its values are checked against a replay on the GPU itself.
/// `BURITI_TEST_MODEL=... cargo test logprobs_real_model_on_the_gpu -- --ignored --nocapture`
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a real GPU and a model"]
fn logprobs_real_model_on_the_gpu() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let m = Model::load_with(std::path::Path::new(&path), false).expect("load model");
    let sel = std::env::var("BURITI_TEST_ADAPTER").map(|s| crate::gpu::select::AdapterSelector::parse(&s)).unwrap_or(crate::gpu::select::AdapterSelector::Best);
    let mut g = Gpu::open(&m, &sel, 512).expect("open the GPU");
    g.enable_prefill(64).expect("GPU prefill");
    let ids = prompt_ids(&m, "The capital of France is");
    let o = go(&m, &ids, 12, greedy(Some(3)), &[], Kind::Chat, None, Some(&g));
    let content = o.lp["content"].as_array().unwrap();
    assert_eq!(content.len(), o.generated.len());
    let mut logits = g.prefill(&ids, 0).expect("prefill");
    let mut worst = 0.0f32;
    for (k, (&id, e)) in o.generated.iter().zip(content).enumerate() {
        let want = dump_logprobs(&logits)[id as usize];
        worst = worst.max((e["logprob"].as_f64().unwrap() as f32 - want).abs());
        logits = g.forward(id, ids.len() + k).expect("forward");
    }
    eprintln!("GPU: {} entries, largest difference from the replay {worst:.6}", content.len());
    assert!(worst < 0.02, "{worst}");
}
