//! The choice at the load of the experts that live on the card (`expert_start.rs`, a72), the counts that are kept, and the ignored run on the real OLMoE file.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use super::super::model::gpu_moe_kit::{tmp_path, write_moe, Gt, MoeSpec, QkNorm};
use super::super::Loaded;
use super::*;

/// A card that is never asked.
struct Nobody(Arc<AtomicUsize>);

impl expert_card::Side for Nobody {
    fn run(&self, _: usize, _: &[usize], _: &[f32], _: &mut dyn FnMut()) -> Result<Vec<f32>, String> {
        self.0.fetch_add(1, SeqCst);
        Err("nobody is here".into())
    }
}

fn card(n_layer: usize, n_expert: usize) -> Arc<Card> {
    Arc::new(Card::new(Placement::default(), 2, n_layer, n_expert, Box::new(Nobody(Default::default()))))
}

fn folder(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("buriti-a72-{tag}-{}", std::process::id()))
}

fn load(rows: &[(u64, &[u64])]) -> Load {
    Load { layers: rows.iter().map(|(t, e)| Layer { tokens: *t, experts: e.to_vec() }).collect() }
}

#[test]
fn a72_expert_memory_limit_leaves_room_on_the_card() {
    // 15% of 4096 is 614 MiB
    assert_eq!(limit(Some(3900), Some(4096), None), Some((3900 - 614) * MIB));
    assert_eq!(limit(Some(3900), Some(4096), Some(1000)), Some(1000 * MIB), "less was asked for");
    assert_eq!(limit(Some(3900), Some(4096), Some(9000)), Some((3900 - 614) * MIB), "more than there is");
    assert_eq!(limit(Some(1000), Some(2048), None), Some(488 * MIB), "at least 512 MiB stay free");
    assert_eq!(limit(Some(300), Some(2048), None), Some(0));
    assert_eq!(limit(None, None, None), None, "nobody knows");
    assert_eq!(limit(None, None, Some(700)), Some(700 * MIB));
}

/// Plant 6 (the limit) shows here too.
#[test]
fn a72_expert_places_follow_the_counts_then_the_fixed_order() {
    let uses = load(&[(10, &[0, 9, 1, 0]), (10, &[0, 0, 0, 10])]);
    let p = places(&uses, 4, &[10, 10], 45);
    assert_eq!(p, Placement { layers: vec![vec![0, 1, 2], vec![3]], bytes: 40 });
    assert_eq!(places(&uses, 4, &[10, 10], 45), p, "the same counts give the same places");
    assert_eq!(places(&Load::default(), 4, &[10, 10], 35), Placement { layers: vec![vec![0, 1], vec![0]], bytes: 30 });
}

/// Plant 10: the counts of a model of another shape.
#[test]
fn a72_expert_counts_are_kept_between_loads() {
    let dir = folder("uses");
    let _ = std::fs::remove_dir_all(&dir);
    let file = uses_file(&dir, "olmoe.gguf|4213512192|17;");
    assert_ne!(file, uses_file(&dir, "olmoe.gguf|4213512192|18;"), "another date is another file");
    assert!(!file.to_string_lossy().contains("olmoe"));
    assert_eq!(read_uses(&file, 2, 3), Load::default(), "no file yet");

    let c = card(2, 3);
    let before = load(&[(100, &[70, 20, 10]), (100, &[1, 2, 97])]);
    let s = Split { card: c.clone(), uses: Some(Uses { file: file.clone(), before, saved: Mutex::new(0) }) };
    let token = || {
        c.count(0, &[(0, 0.5), (2, 0.5)], 0);
        c.count(1, &[(1, 1.0)], 0);
    };
    (0..63).for_each(|_| token());
    s.after_answer();
    assert!(!file.exists(), "63 tokens are not worth a write");
    token();
    s.after_answer();
    let want = load(&[(164, &[134, 20, 74]), (164, &[1, 66, 97])]);
    assert_eq!(read_uses(&file, 2, 3), want);
    // the counts of this load are added to the old ones, not to the ones already written
    (0..64).for_each(|_| token());
    s.after_answer();
    assert_eq!(read_uses(&file, 2, 3), load(&[(228, &[198, 20, 138]), (228, &[1, 130, 97])]));

    assert_eq!(read_uses(&file, 2, 4), Load::default(), "a model with other experts");
    assert_eq!(read_uses(&file, 3, 3), Load::default(), "a model with other layers");
    write_uses(&file, &load(&[(300_000, &[300_000, 4, 0]), (300_000, &[8, 0, 0])])).unwrap();
    assert_eq!(read_uses(&file, 2, 3), load(&[(75_000, &[75_000, 1, 0]), (75_000, &[2, 0, 0])]), "old habits fade");
    for bad in ["", "{", "[]", "{\"tokens\":[1,-2],\"experts\":[[1,2,3],[1,2,3]]}"] {
        std::fs::write(&file, bad).unwrap();
        assert_eq!(read_uses(&file, 2, 3), Load::default(), "{bad:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Plants 13 and 14: a card that makes its layers slower than the processor alone is switched off after two answers, and only then.
#[test]
fn a72_expert_judge_switches_a_slow_card_off_after_two_answers() {
    use expert_card::{JUDGE_PICKS, JUDGE_SLOWER};
    let ms = |part: f64| (part * 0.1 * 1e6 * JUDGE_PICKS as f64) as u64; // the time of JUDGE_PICKS picks at `part` of 0.1 ms each
    let new = || Card::new(Placement::default(), 4, 2, 8, Box::new(Nobody(Default::default()))).timed(0.1);
    // too few picks: nothing is said, and they wait for the next answer
    let c = new();
    c.spend(ms(3.0) / 2, JUDGE_PICKS as usize / 2);
    assert_eq!(c.judge(), None);
    c.spend(ms(3.0) / 2, JUDGE_PICKS as usize / 2);
    let part = c.judge().expect("enough picks now");
    assert!((part - 3.0).abs() < 1e-6, "{part}");
    assert!(c.on(), "one slow answer is not enough");
    assert_eq!(c.spent(), (0, 0), "a judgement starts the count again");
    // a fast answer in between forgives the slow one
    c.spend(ms(0.6), JUDGE_PICKS as usize);
    assert!(c.judge().is_some_and(|p| p < 1.0) && c.on());
    c.spend(ms(JUDGE_SLOWER + 0.1), JUDGE_PICKS as usize);
    assert!(c.judge().is_some() && c.on());
    c.spend(ms(JUDGE_SLOWER + 0.1), JUDGE_PICKS as usize);
    assert!(c.judge().is_some());
    assert!(!c.on(), "two slow answers in a row switch the card off");
    assert!(c.why_off().is_some_and(|w| w.contains("two answers in a row")), "{:?}", c.why_off());
    assert_eq!(c.judge(), None, "a card that is off is not judged");
    // just under the bound is not slow
    let c = new();
    for _ in 0..3 {
        c.spend(ms(JUDGE_SLOWER - 0.05), JUDGE_PICKS as usize);
        assert!(c.judge().is_some() && c.on());
    }
    // without a time of the processor there is no judge
    let c = Card::new(Placement::default(), 4, 2, 8, Box::new(Nobody(Default::default())));
    c.spend(ms(9.0), JUDGE_PICKS as usize);
    c.spend(ms(9.0), JUDGE_PICKS as usize);
    assert!(c.judge().is_none() && c.on());
}

/// Plant 8: the request after this one must not find the card on the session. A card that failed is not offered.
#[test]
fn a72_expert_card_leaves_the_session_with_the_request() {
    let path = tmp_path("a72-slot");
    write_moe(&MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q8_0, QkNorm::Off), &path);
    let model = Model::load_with(&path, true).unwrap();
    std::fs::remove_file(&path).ok();
    let session = Arc::new(Mutex::new(model.new_session(64)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let asked = Arc::new(AtomicUsize::new(0));
    let place = Placement { layers: vec![(0..8).collect(); 2], bytes: 1 };
    let split = Split { card: Arc::new(Card::new(place, 2, 2, 8, Box::new(Nobody(asked.clone())))), uses: None };
    let l = Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots: Default::default(), gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: Some(split), _trim: Default::default() };
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    l.with_slot(b"a", &tx, |s, pool| {
        assert!(s.expert_card.is_none());
        s.expert_card = l.expert_split.as_ref().and_then(|x| x.for_request());
        assert!(s.expert_card.is_some());
        pool.install(|| l.model.forward(s, 5, 0, true));
    });
    assert_eq!(asked.load(SeqCst), 1, "the first layer asked, failed, and the second did not ask");
    assert!(l.session.lock().unwrap().expert_card.is_none(), "the card stayed on the session");
    assert!(l.expert_split.as_ref().unwrap().for_request().is_none(), "a card that failed is offered to the next request");
}

#[cfg(feature = "gpu")]
mod real {
    use super::*;
    use crate::engine::ChatMsg;
    use crate::gpu::device::GpuDevice;
    use crate::gpu::expert::CardExperts;
    use crate::gpu::select::AdapterSelector;
    use std::time::Instant;

    const N: usize = 64;

    fn env(k: &str) -> Option<String> {
        std::env::var(k).ok().filter(|v| !v.is_empty())
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
    }

    fn ask(m: &Model, q: &str) -> Vec<u32> {
        m.tok.chat_prompt_think(&[ChatMsg { role: "user".into(), content: q.into() }], None, false)
    }

    /// `N` greedy tokens (fewer when `until` passes; the end of the answer is not looked at, so that every run has the same length) and the tokens per second.
    fn answer(m: &Model, card: Option<&Arc<Card>>, prompt: &[u32], until: Instant) -> (Vec<u32>, f64) {
        let mut s = m.new_session(512);
        m.forward_batch(&mut s, prompt, 0, true);
        s.expert_card = card.cloned();
        let mut out = vec![argmax(&s.logits)];
        let t = Instant::now();
        while out.len() < N && Instant::now() < until {
            m.forward(&mut s, out[out.len() - 1], prompt.len() + out.len() - 1, true);
            out.push(argmax(&s.logits));
        }
        let speed = (out.len() - 1) as f64 / t.elapsed().as_secs_f64().max(1e-9);
        (out, speed)
    }

    fn text(m: &Model, ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&i| m.tok.token_bytes(i)).collect::<Vec<u8>>()).into_owned()
    }

    fn same(a: &[u32], b: &[u32]) -> String {
        let n = a.len().min(b.len());
        let k = a.iter().zip(b).take_while(|(x, y)| x == y).count();
        if k == n { format!("the same {n} tokens") } else { format!("the same up to token {k} of {n}") }
    }

    /// The real file, with the experts on the card and without, by turns, in one process with one device. After the file is read: two minutes at most.
    ///
    /// Two runs. The first, with `BURITI_FLOAT_ACT=1`, writes the greedy tokens with float activations to `BURITI_EXPERT_TOKENS` (no card is opened; float is slow, so it
    /// may write fewer than 64 tokens). The second measures and compares with that file. The switch for float is read once per process, hence two.
    ///
    /// `BURITI_TEST_MODEL=<OLMoE .gguf>`, `BURITI_TEST_ADAPTER=<selector>` (default best), `BURITI_TEST_THREADS=<n>` (default all),
    /// `BURITI_EXPERT_SPLIT_MB=<n>` (default: what is free, less a reserve), `BURITI_EXPERT_SPLIT_MOST=<n>` (default: the timing at the load).
    #[test]
    #[ignore = "needs BURITI_TEST_MODEL=<OLMoE .gguf> and a real GPU, alone in its process: a72_expert_real_olmoe"]
    fn a72_expert_real_olmoe() {
        let path = PathBuf::from(env("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL to the OLMoE file"));
        let threads = env("BURITI_TEST_THREADS").and_then(|v| v.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get()));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let t = Instant::now();
        let m = Model::load(&path).expect("the model must load");
        m.expert_split_support().expect("this model must be divisible by expert");
        println!("model read in {:.1} s; {threads} threads", t.elapsed().as_secs_f64());
        let start = Instant::now();
        let until = |s: u64| start + std::time::Duration::from_secs(s);
        let prompt = ask(&m, "Explain in a few sentences why the sky is blue.");
        let tokens_file = env("BURITI_EXPERT_TOKENS").map(PathBuf::from);

        if std::env::var_os("BURITI_FLOAT_ACT").is_some() {
            let (ids, _) = pool.install(|| answer(&m, None, &prompt, until(110)));
            let file = tokens_file.expect("set BURITI_EXPERT_TOKENS to the file to write");
            std::fs::write(&file, serde_json::to_string(&ids).unwrap()).unwrap();
            return println!("FLOAT: {} greedy tokens written: {:?}", ids.len(), text(&m, &ids));
        }
        let float: Option<Vec<u32>> = tokens_file.and_then(|f| std::fs::read(f).ok()).and_then(|b| serde_json::from_slice(&b).ok());

        // the counts come from ANOTHER question, as they would in the app
        let uses = {
            let other = ask(&m, "Write a short story about a dog that finds a map.");
            let counter = card(m.cfg.n_layer, m.cfg.n_expert); // nothing is on it: it only counts
            pool.install(|| answer(&m, Some(&counter), &other, until(20)));
            counter.load()
        };
        assert!(tokens_of(&uses) > 0, "nothing was counted");

        let sel = env("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best);
        let _one = crate::gpu::device::test_gpu_lock();
        let dev = GpuDevice::shared(&sel).expect("a GPU"); // the shared device is never dropped (D229)
        assert!(!dev.report.software, "a software adapter says nothing about a card");
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let memory = || rt.block_on(crate::gpu::free_memory(dev.name()));
        let before = memory();
        let limit = limit(before.map(|x| x.0), before.map(|x| x.1), number("BURITI_EXPERT_SPLIT_MB")).expect("set BURITI_EXPERT_SPLIT_MB: the free memory is not known");
        let place = places(&uses, m.cfg.n_expert, &m.expert_bytes(), limit);
        let n: usize = place.layers.iter().map(Vec::len).sum();
        let t = Instant::now();
        let side = CardExperts::new(dev.clone(), &m.expert_sources(&place), m.cfg.n_expert_used).expect("the upload");
        println!("adapter {} ({}): {n} of {} experts, {} MiB of buffers, uploaded in {:.1} s; free memory {before:?} -> {:?} MiB (free, total)", dev.name(), dev.report.backend, m.cfg.n_layer * m.cfg.n_expert, side.bytes / MIB, t.elapsed().as_secs_f64(), memory());
        pool.install(|| m.expert_check(&side, &place)).expect("the card must agree with the float product");
        let timed = pool.install(|| m.expert_times(&side, &place)).expect("timing");
        let most = number("BURITI_EXPERT_SPLIT_MOST").map_or(timed.most, |n| n as usize);
        println!("one expert: processor {:.3} ms, card {:.3} ms, trip {:.3} ms; at most {most} of {} picks per layer on the card", timed.one.cpu, timed.one.card, timed.trip, m.cfg.n_expert_used);
        if most == 0 {
            return println!("VERDICT: the card would not make this layer faster here; set BURITI_EXPERT_SPLIT_MOST to measure anyway");
        }
        println!("places by the counts of another question: {:.1}% of ITS picks are there", 100.0 * place.hit_share(&uses));
        let card = Arc::new(Card::new(place, most, m.cfg.n_layer, m.cfg.n_expert, Box::new(side)).timed(timed.one.cpu));

        let (mut off, mut on) = (Vec::new(), Vec::new());
        let (mut plain, mut split): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
        for round in 0..4 {
            if round > 1 && Instant::now() > until(85) {
                break; // at least two rounds, each with both ways
            }
            for k in 0..2 {
                let with = (k + round) % 2 == 1; // the other one goes first in the next round
                let (ids, speed) = pool.install(|| answer(&m, with.then_some(&card), &prompt, until(115)));
                let (list, first) = if with { (&mut on, &mut split) } else { (&mut off, &mut plain) };
                println!("round {round}: {} {speed:.2} tokens/s ({} tokens)", if with { "card and processor" } else { "processor alone   " }, ids.len());
                if with {
                    // what the app does between two answers; a card that the judge switched off ends the measurement
                    let part = card.judge();
                    println!("  judge: {}", part.map_or("too few picks".to_string(), |p| format!("the layers that used the card took {:.0}% of the time of the processor alone", 100.0 * p)));
                }
                if !card.on() {
                    return println!("VERDICT: the judge switched the card off: {:?}", card.why_off());
                }
                if first.is_empty() {
                    *first = ids;
                } else {
                    let n = first.len().min(ids.len());
                    assert_eq!(ids[..n], first[..n], "one load, one text");
                }
                list.push(speed);
            }
        }
        assert!(card.on(), "the card failed: {:?}", card.why_off());
        for (li, (hits, all)) in card.served().iter().enumerate().filter(|(_, x)| x.1 > 0) {
            println!("layer {li:2}: {:5.1}% of the picks on the card", 100.0 * *hits as f64 / *all as f64);
        }
        let (hits, all) = card.served().iter().fold((0u64, 0u64), |a, x| (a.0 + x.0, a.1 + x.1));
        println!("all layers: {:.1}%", 100.0 * hits as f64 / all.max(1) as f64);
        println!("greedy text, card against processor alone: {}", same(&split, &plain));
        match &float {
            Some(f) => println!("greedy text, card against float: {}; processor alone against float: {}", same(&split, f), same(&plain, f)),
            None => println!("greedy text against float: not compared (no BURITI_EXPERT_TOKENS file)"),
        }
        println!("card:      {:?}", text(&m, &split));
        println!("processor: {:?}", text(&m, &plain));
        let mid = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
        };
        let (a, b) = (mid(&mut off), mid(&mut on));
        println!("VERDICT: {b:.2} tokens/s with the card, {a:.2} without: {:+.1}% ({} rounds, {:.0} s in all)", 100.0 * (b / a - 1.0), off.len(), start.elapsed().as_secs_f64());
    }
}
