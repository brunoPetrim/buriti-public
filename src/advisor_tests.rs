//! Tests of the model advisor. Planted defects: `BURITI_PLANT_A29_ADVISOR=1..8` (list at `plant` in advisor.rs); the test that fails is
//! 1 `what_does_not_fit_is_never_offered`, 2 `the_memory_the_person_writes_limits_the_answer`, 3 the same, 4 `very_small_quantizations_come_last`,
//! 5 `requests_nothing_here_does_are_said_so`, 6 `one_row_per_model`, 7 `short_words_do_not_match_inside_longer_ones`, 8 `an_empty_request_is_not_answered`.

use super::*;

const ANY: Machine = Machine { ram_gb: None, threads: 64, native_engine: false };

fn all() -> Vec<&'static CatalogEntry> {
    catalog::CATALOG.iter().collect()
}
fn ask(text: &str) -> Advice {
    advise(text, &[], &all(), &ANY, &|_| "unknown")
}
fn entry(a: &Advice, i: usize) -> &'static CatalogEntry {
    catalog::find(a.suggestions[i].id).expect("a suggestion is always a catalog model")
}

#[test]
fn a_task_gets_models_built_for_it() {
    let a = ask("help me write code in python");
    assert_eq!(a.status, "ok");
    assert!(entry(&a, 0).coding, "{a:?}");
    let a = ask("autocomplete in my editor");
    assert!(COMPLETION_ONLY.contains(&a.suggestions[0].id), "{a:?}");
    let a = ask("translate this letter into french");
    assert_eq!(a.suggestions[0].id, "translategemma-4b", "{a:?}");
    let a = ask("semantic search over my notes");
    assert!(!a.suggestions.is_empty() && (0..a.suggestions.len()).all(|i| entry(&a, i).embedding && !entry(&a, i).rerank), "{a:?}");
    let a = ask("transcribe this audio recording");
    assert_eq!(a.suggestions[0].id, "voxtral-mini-3b", "{a:?}");
    let a = ask("write an email to my boss");
    assert_eq!(a.status, "ok");
    assert!(a.suggestions.len() == 3 && (0..3).all(|i| !entry(&a, i).embedding), "{a:?}");
}

#[test]
fn what_does_not_fit_is_never_offered() {
    let a = advise("write an email", &[], &all(), &ANY, &|_| "no_fit");
    assert_eq!((a.status, a.suggestions.len()), ("none_fits", 0));
    let a = advise("write an email", &[], &all(), &ANY, &|e| if e.min_ram_gb <= 2 { "fits" } else { "no_fit" });
    assert!(!a.suggestions.is_empty() && (0..a.suggestions.len()).all(|i| entry(&a, i).min_ram_gb <= 2), "{a:?}");
    let small = Machine { ram_gb: Some(3.8), threads: 4, native_engine: false };
    let a = advise("write an email", &[], &all(), &small, &|_| "unknown");
    assert!(!a.suggestions.is_empty() && (0..a.suggestions.len()).all(|i| entry(&a, i).min_ram_gb <= 4), "{a:?}");
}

#[test]
fn the_memory_the_person_writes_limits_the_answer() {
    let a = ask("I have 4 GB and want to write emails");
    assert_eq!(a.stated_gb, Some(4.0));
    assert!(!a.suggestions.is_empty() && (0..a.suggestions.len()).all(|i| entry(&a, i).min_ram_gb <= 4), "{a:?}");
    // no audio model fits 2 GB: said so, and no chat model is offered in its place
    let a = ask("I have 2 GB and want to transcribe audio");
    assert_eq!((a.status, a.suggestions.len()), ("none_fits", 0), "{a:?}");
    assert_eq!(parse_gb("8go de ram"), Some(8.0));
    assert_eq!(parse_gb("tenho 8 gigas"), Some(8.0));
    assert_eq!(parse_gb("1,5 gb"), Some(1.5));
    assert_eq!(parse_gb("5 good reasons"), None);
}

#[test]
fn very_small_quantizations_come_last() {
    let base = catalog::find("qwen2.5-0.5b").unwrap();
    let tiny_bits = CatalogEntry { id: "fake-iq1s", name: "Fake A", released: "2099-01", ..*base };
    let normal = CatalogEntry { id: "fake", name: "Fake B", released: "2000-01", ..*base };
    let a = advise("write an email", &[], &[&tiny_bits, &normal], &ANY, &|_| "fits");
    assert_eq!(a.suggestions[0].id, "fake", "{a:?}");
    assert!(a.suggestions[1].reasons.contains(&"lowbits"));
}

#[test]
fn one_row_per_model() {
    let base = catalog::find("qwen2.5-0.5b").unwrap();
    let a1 = CatalogEntry { id: "fake-a", name: "Fake (Q8_0)", ..*base };
    let a2 = CatalogEntry { id: "fake-b", name: "Fake (Q4_K_M)", ..*base };
    let a = advise("write an email", &[], &[&a1, &a2], &ANY, &|_| "fits");
    assert_eq!(a.suggestions.len(), 1, "{a:?}");
}

#[test]
fn requests_nothing_here_does_are_said_so() {
    for (text, status) in [("create an image of a cat", "image"), ("make a short video of my dog", "video"), ("search the internet for news", "unsupported"), ("desenhe um gato", "image")] {
        let a = ask(text);
        assert_eq!((a.status, a.suggestions.len()), (status, 0), "{text}");
    }
    // a task word wins: this is a program, not a picture
    assert_eq!(ask("write code to create an image gallery").status, "ok");
}

#[test]
fn an_empty_request_is_not_answered() {
    let a = ask("   ");
    assert_eq!((a.status, a.suggestions.len()), ("empty", 0));
    let a = advise("", &["code".to_string()], &all(), &ANY, &|_| "unknown");
    assert_eq!(a.status, "ok");
    assert!(entry(&a, 0).coding);
    let a = ask("zzz qqq");
    assert_eq!(a.status, "general");
    assert!(!a.suggestions.is_empty());
}

#[test]
fn short_words_do_not_match_inside_longer_ones() {
    let a = ask("quero estudar a democracia");
    assert_eq!(a.status, "ok");
    assert!((0..a.suggestions.len()).all(|i| !READS_DOCUMENTS.contains(&a.suggestions[i].id)), "{a:?}");
    assert!(has("usar ocr nisso", &["ocr"]));
}

#[test]
fn the_ram_is_read_when_cjk_text_follows_the_unit() {
    for q in ["4GBのPCで使いたい", "我的电脑有4GB内存", "4 GB", "4gb.", "4 Go de RAM", "4 ГБ памяти"] {
        assert_eq!(super::parse_gb(&q.to_lowercase()), Some(4.0), "{q}");
    }
    for q in ["4 gbit", "4 goals", "4 гбайт"] {
        assert_eq!(super::parse_gb(q), None, "{q}");
    }
}

/// The request sets of the study (private docs: the test does nothing where they are not there). Only the models of the study's sample are
/// offered, so the numbers compare with `baseline.js` (top-3: 100% on the set it was written with, 69.4% on the held-out one).
#[test]
fn the_request_sets_of_the_study() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/specs/model-advisor");
    let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok().and_then(|s| serde_json::from_str::<Vec<Value>>(&s).ok());
    let Some(paragraphs) = read("paragraphs.json") else { return };
    let pool: Vec<&CatalogEntry> = paragraphs.iter().filter_map(|p| p["id"].as_str().and_then(catalog::find)).collect();
    for (file, floor) in [("requests.json", 0.85), ("requests-heldout.json", 0.55)] {
        let Some(requests) = read(file) else { continue };
        let (mut n, mut top1, mut top3, mut harmful) = (0, 0, 0, 0);
        for r in &requests {
            let a = advise(r["text"].as_str().unwrap_or(""), &[], &pool, &ANY, &|_| "unknown");
            let gb = r["ram_gb"].as_f64();
            harmful += a.suggestions.iter().filter(|s| gb.is_some_and(|g| catalog::find(s.id).unwrap().min_ram_gb as f64 > g)).count();
            if r["none_fits"].as_bool() == Some(true) {
                continue;
            }
            let ok = |id: &str| r["acceptable"].as_array().is_some_and(|l| l.iter().any(|v| v.as_str() == Some(id)));
            n += 1;
            top1 += a.suggestions.first().is_some_and(|s| ok(s.id)) as usize;
            let hit = a.suggestions.iter().any(|s| ok(s.id));
            top3 += hit as usize;
            if !hit {
                println!("miss {}: {:?} got {:?}", r["id"], r["text"], a.suggestions.iter().map(|s| s.id).collect::<Vec<_>>());
            }
        }
        println!("{file}: n={n} top1={top1} top3={top3} harmful={harmful}");
        assert_eq!(harmful, 0, "{file}");
        assert!(top3 as f64 >= floor * n as f64, "{file}: top3 {top3} of {n}");
    }
}
