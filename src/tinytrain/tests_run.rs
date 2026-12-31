//! The driver (DS-8d): a whole run on a small text (vocabulary, tokens, steps, checkpoints, samples, held-out loss, export), a run
//! that was stopped or killed and resumed against one that never stopped, the samples, the refusals, the job as JSON and the lines
//! of the child process. Planted defects 6 to 12 of `BURITI_PLANT_A72_TX` fail here.
//!
//! The model of these tests has about 25 thousand parameters and a step is about 4 million multiply-adds (arithmetic): the whole
//! file should run in a few seconds. Nothing here ran before the lead's first build.
//!
//! The two texts below were written by a small script (the author's scratch folder, `corpus.js`), which also applied the rules of
//! `tinydata` to them: of the 14 paragraphs of `TEXT_SHORT`, 2 are held out at 20% (69 tokens with a byte vocabulary: 4 sequences
//! of 16) and the other 12 give 492 training tokens: 30 sequences, 7 batches of 4 in an epoch. So a run of 20 steps crosses an epoch
//! at step 8, which the resume tests need. Of the 80 paragraphs of `TEXT_LONG`, 15 are held out.

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use super::child::{decode_event, encode_end, encode_update, End, Event};
use super::export::{llama_cpp_loadable, q8_ready};
use super::model::{Example, Layout, TinyModel};
use super::optim::Trainer;
use super::run::*;
use super::tests_export::{clear_sequence, engine_logits, micro_cfg, noisy_model, worst_share, Tmp};
use crate::tinydata::{Split, TokenFile, Vocab};

const TEXT_SHORT: &str = "Sun with ran cat over river.\n\n\
Ran red new jumped bird ate!\n\n\
The sun happy sad new a the river river.\n\n\
Tree saw a river house sad small.\n\n\
River little ran sad tree a!\n\n\
House small little sad small a sat under ate dog.\n\n\
A played little sad moon new moon happy bird saw.\n\n\
Jumped the and ate river under new old.\n\n\
Under sat big bird bird slept.\n\n\
House over house sad bird slept small jumped big sad.\n\n\
Slept new fish red fish and!\n\n\
Ran slept sun happy sun slept ate house ate.\n\n\
Little with river slept sat with new with with.\n\n\
Saw sun over with new under and tree!\n";

pub(super) const TEXT_LONG: &str = "Jumped and little played sun red ran moon the under.\n\n\
Slept house old a old tree red small!\n\n\
Slept dog sat fish bird saw and dog.\n\n\
Old moon a the saw cat small moon!\n\n\
Small sad old house house and ate.\n\n\
Big ran tree cat saw ran a moon moon played.\n\n\
Old moon big dog under saw.\n\n\
Saw jumped saw saw river big!\n\n\
Happy cat sun a sun bird slept bird.\n\n\
Fish little saw big red small under happy!\n\n\
Moon moon moon the over small.\n\n\
Ate small happy a played sun played bird.\n\n\
Fish moon sun over house big ran.\n\n\
Saw a jumped cat a under.\n\n\
With river dog with ate small tree.\n\n\
Under moon old jumped tree sun.\n\n\
Cat new tree happy slept the.\n\n\
A sun under old old river a sad sat bird.\n\n\
Ate and under fish moon moon jumped old!\n\n\
Sun the cat sun house big cat played happy jumped.\n\n\
Cat little river red river the.\n\n\
With and played red tree jumped old new a!\n\n\
Dog cat happy sat the moon with!\n\n\
Big the small saw old sad big bird bird old.\n\n\
House sun and with played a cat over.\n\n\
Saw a a sad sun the new.\n\n\
Ate moon slept sad ran sat under!\n\n\
Ate cat new sat little sad under big river sun!\n\n\
Bird sat a sad over small fish.\n\n\
Over sun jumped small tree tree sat big river!\n\n\
The bird little a under slept ran sun little little.\n\n\
Small dog house new saw ran small sad!\n\n\
Cat river and slept ate new dog small.\n\n\
Big the big bird cat with red happy red!\n\n\
Played old fish saw with sat sad cat ate red!\n\n\
Under ate old sat jumped tree dog cat over jumped!\n\n\
House cat sat the house ate river!\n\n\
Sat new moon red house with!\n\n\
Over the river slept played jumped tree a the river!\n\n\
Happy ran dog cat ran saw!\n\n\
Saw little sun big jumped moon and slept.\n\n\
The and happy sat tree with house dog jumped dog.\n\n\
Fish saw sat dog red with!\n\n\
And cat river and big fish.\n\n\
Old under ran new happy bird small slept a over.\n\n\
Over ran and and saw small bird river.\n\n\
Dog fish little sat saw a fish saw new sad.\n\n\
Old with the ate with house a big house.\n\n\
Jumped little old old ate sat cat!\n\n\
New a sad ran cat jumped.\n\n\
Red red tree sad over ran slept.\n\n\
Ate dog old little tree a jumped moon cat the.\n\n\
House old bird red ran tree slept a bird.\n\n\
Tree played tree moon a and under sun sat under.\n\n\
Under and slept under and and and red!\n\n\
Slept new big with small dog red house red.\n\n\
Ate cat played sat little saw old slept dog old.\n\n\
Fish under a cat house under and slept!\n\n\
River house dog new with sat river saw.\n\n\
The big dog moon and happy!\n\n\
Small and cat saw with and dog.\n\n\
Red old moon ran with little.\n\n\
Over over played under slept big.\n\n\
Over over ate saw jumped tree a river red sat.\n\n\
Red tree jumped and happy sat over sat.\n\n\
Small sat sat little tree ran moon slept played.\n\n\
Ate house cat small jumped little bird and.\n\n\
Sun under little under a ran sad bird!\n\n\
Moon dog ate cat saw dog sat under happy cat!\n\n\
Jumped big and small new old cat over!\n\n\
Jumped ran fish tree sad sun the new moon tree!\n\n\
Saw house slept sad jumped a fish.\n\n\
House bird cat old sat old played.\n\n\
Moon little under river under bird sun.\n\n\
Happy moon cat little a new.\n\n\
Old dog with cat ate sad played old.\n\n\
Small happy new played sat cat the!\n\n\
Bird river under ate a sun fish over.\n\n\
Little old sun with tree tree.\n\n\
Sat and little over jumped fish.\n";

pub(super) fn micro_plan(vocab_size: usize, steps: u64) -> Plan {
    Plan {
        name: "custom".to_string(),
        model: micro_cfg(vocab_size, 16, true, false),
        vocab_size,
        batch: 4,
        steps,
        lr: 1e-2,
        accum: 1,
        grad_slots: 2,
        ckpt_every: 5,
        eval_every: 5,
        sample_every: 10,
        eval_batches: 3,
        sample_tokens: 10,
        heldout_per_10k: 2000,
        vocab_max_bytes: 0,
    }
}

/// A job in the folder `name` of `tmp`, reading `text` (a path that several jobs may share).
fn job(tmp: &Tmp, name: &str, text: &Path, plan: Plan) -> Spec {
    let dir = tmp.path(name);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = Spec::new(text, &dir.join("work"), &dir.join("model.gguf"), plan);
    s.min_free_mb = 0;
    s
}

fn write_text(tmp: &Tmp, text: &str) -> PathBuf {
    let p = tmp.path("text.txt");
    std::fs::write(&p, text).unwrap();
    p
}

fn go(spec: &Spec) -> (Result<RunEnd, String>, Vec<Update>) {
    let cancel = AtomicBool::new(false);
    let mut ups: Vec<Update> = Vec::new();
    let r = run(spec, &cancel, &mut |u: &Update| ups.push(u.clone()));
    (r, ups)
}

/// Runs and asks for a stop as soon as step `stop_at` is reported.
fn go_until(spec: &Spec, stop_at: u64) -> Result<RunEnd, String> {
    let cancel = AtomicBool::new(false);
    run(spec, &cancel, &mut |u: &Update| {
        if let Update::Step(s) = u {
            if s.step == stop_at {
                cancel.store(true, Ordering::SeqCst);
            }
        }
    })
}

fn done(r: Result<RunEnd, String>) -> Done {
    match r {
        Ok(RunEnd::Done(d)) => d,
        Ok(other) => panic!("the run did not finish: {other:?}"),
        Err(e) => panic!("the run failed: {e}"),
    }
}

/// The trained model of a finished or stopped job, from its checkpoint.
fn from_checkpoint(spec: &Spec, steps: u64) -> (Trainer, Vocab) {
    let vocab = Vocab::load(&vocab_path(&spec.work)).expect("the vocabulary of the run");
    let t = Trainer::load(spec.plan.model_cfg(vocab.len()), spec.plan.train_cfg(steps), &checkpoint_path(&spec.work)).expect("the checkpoint of the run");
    (t, vocab)
}

/// The held-out loss computed without the driver's code: the first sequences of the held-out part read straight from the token
/// file, through `mean_loss`.
fn heldout_by_hand(model: &TinyModel<f32>, spec: &Spec, vocab: &Vocab) -> Option<f64> {
    let seq = spec.plan.seq();
    let mut f = TokenFile::open(&tokens_path(&spec.work), vocab).unwrap();
    let windows = (f.len(Split::HeldOut).saturating_sub(1) / seq as u64).min((spec.plan.batch * spec.plan.eval_batches) as u64);
    if windows == 0 {
        return None;
    }
    let mut ex = Vec::new();
    for w in 0..windows {
        let mut row = Vec::new();
        f.read(Split::HeldOut, w * seq as u64, seq + 1, &mut row).unwrap();
        ex.push(Example::next_token(&row));
    }
    Some(model.mean_loss(&ex))
}

/// One whole run: the phases in order, a step line for every step, a falling loss, samples, a held-out loss that equals a
/// computation by hand, a checkpoint and a file that the own engine loads with the logits of the trained model.
/// Catches plants 10 (held-out loss on the training part) and 11 (the first weights are exported).
#[test]
fn a72_tx_run_trains_samples_and_exports() {
    let tmp = Tmp::new("run");
    let text = write_text(&tmp, TEXT_LONG);
    let spec = job(&tmp, "a", &text, micro_plan(300, 30));
    let (r, ups) = go(&spec);
    let d = done(r);

    let mut phases: Vec<&str> = ups.iter().filter_map(|u| if let Update::Phase { phase, .. } = u { Some(*phase) } else { None }).collect();
    phases.dedup();
    assert_eq!(phases, vec!["vocabulary", "tokenizing", "training", "exporting"]);
    let steps: Vec<&StepInfo> = ups.iter().filter_map(|u| if let Update::Step(s) = u { Some(s) } else { None }).collect();
    assert_eq!(steps.iter().map(|s| s.step).collect::<Vec<u64>>(), (1..=30).collect::<Vec<u64>>(), "one line per step, in order");
    assert!(steps.iter().all(|s| s.total == 30 && s.loss.is_finite() && s.tokens_per_s > 0.0 && s.eta_s >= 0.0 && s.grad_norm.is_finite()));
    assert!(steps[3].heldout.is_none() && steps[4].heldout.is_some(), "the first held-out loss comes at step 5");
    let mean = |xs: &[&StepInfo]| xs.iter().map(|s| s.loss).sum::<f64>() / xs.len() as f64;
    let (first, last) = (mean(&steps[..5]), mean(&steps[25..]));
    eprintln!("  loss: first five steps {first:.3}, last five {last:.3}; held-out at the end {:?}", d.heldout);
    assert!(last < first - 0.2, "the loss did not fall: {first:.3} at the start, {last:.3} at the end");
    let samples: Vec<u64> = ups.iter().filter_map(|u| if let Update::Sample { step, .. } = u { Some(*step) } else { None }).collect();
    assert_eq!(samples, vec![10, 20, 30]);

    assert_eq!(d.steps, 30);
    assert!(d.out == spec.out && spec.out.is_file());
    assert_eq!(d.bytes, std::fs::metadata(&spec.out).unwrap().len());
    assert!((258..=300).contains(&d.vocab), "the vocabulary has {} tokens", d.vocab);
    assert_eq!(d.params, Layout::new(&spec.plan.model_cfg(d.vocab)).n_params);
    assert!((d.loss - steps[29].loss).abs() < 1e-12);

    let (t, vocab) = from_checkpoint(&spec, 30);
    assert_eq!(t.adam.step, 30, "the last checkpoint is the end of the run");
    assert_eq!(vocab.len(), d.vocab);
    // the held-out loss of the end, against a computation that shares no code with the driver's
    let by_hand = heldout_by_hand(&t.model, &spec, &vocab).expect("TEXT_LONG has a held-out part");
    let got = d.heldout.expect("the run reports a held-out loss");
    assert!((got - by_hand).abs() <= 1e-4 * by_hand.abs().max(1.0), "held-out loss {got} from the driver, {by_hand} by hand");
    // the exported file is the trained model: the engine reading it gives the logits of the checkpoint's weights
    let tk = clear_sequence(&t.model, 12, 3);
    let share = worst_share(&t.model, &spec.out, &tk);
    eprintln!("  trained model: largest difference to the engine, as a share of the largest logit: {share:.2e}");
    assert!(share <= 0.02, "the exported file is not the trained model: the engine differs by {share:e} of the largest logit");
}

fn same_file(a: &Path, b: &Path, what: &str) {
    let (x, y) = (std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
    assert!(x == y, "{what}: {} and {} differ ({} and {} bytes)", a.display(), b.display(), x.len(), y.len());
}

/// A run that was asked to stop (step 14) and one that was killed (at step 12, its last checkpoint being the one of step 10) are
/// resumed and end with the SAME BYTES as a run that never stopped: the final checkpoint (weights, moments, step, place in the
/// data) and the exported file. The run crosses an epoch at step 8, so the place in the data that is saved has an epoch other
/// than 0. A fourth run accumulates two batches per step. Catches plants 6 and 7.
#[test]
fn a72_tx_resume_equals_an_uninterrupted_run() {
    let tmp = Tmp::new("resume");
    let text = write_text(&tmp, TEXT_SHORT);

    // A: never stopped; at step 12 its folder is copied, which is what a kill at that moment leaves behind
    let a = job(&tmp, "a", &text, micro_plan(258, 20));
    let c = job(&tmp, "c", &text, micro_plan(258, 20));
    std::fs::create_dir_all(&c.work).unwrap();
    let cancel = AtomicBool::new(false);
    let mut copied = false;
    let ra = run(&a, &cancel, &mut |u: &Update| {
        if let Update::Step(s) = u {
            if s.step == 12 {
                for f in ["vocab.bin", "tokens.bin", "run.json", "checkpoint.bin"] {
                    std::fs::copy(a.work.join(f), c.work.join(f)).unwrap_or_else(|e| panic!("copying {f}: {e}"));
                }
                copied = true;
            }
        }
    });
    done(ra);
    assert!(copied);
    {
        let killed = Trainer::load(c.plan.model_cfg(258), c.plan.train_cfg(20), &checkpoint_path(&c.work)).expect("the copied checkpoint");
        assert_eq!(killed.adam.step, 10, "the checkpoint a kill at step 12 leaves is the one of step 10");
        let (epoch, cursor) = unpack_position(killed.data_cursor);
        assert!(epoch == 1 && cursor > 0, "after 10 steps of 7 batches per epoch the place in the data is in epoch 1, it is ({epoch}, {cursor})");
    }

    // B: asked to stop at step 14, then resumed
    let mut b = job(&tmp, "b", &text, micro_plan(258, 20));
    match go_until(&b, 14) {
        Ok(RunEnd::Interrupted { step: 14, reason: "cancelled" }) => {}
        other => panic!("a cancel at step 14 must stop the run there with a checkpoint, it gave {other:?}"),
    }
    assert!(!b.out.exists(), "a stopped run writes no model file");
    b.resume = true;
    let (rb, ups) = go(&b);
    done(rb);
    let first = ups.iter().find_map(|u| if let Update::Step(s) = u { Some(s.step) } else { None });
    assert_eq!(first, Some(15), "the resumed run goes on at step 15");

    // C: the killed copy, resumed
    let mut c = c;
    c.resume = true;
    done(go(&c).0);

    for (other, label) in [(&b, "stopped and resumed"), (&c, "killed and resumed")] {
        same_file(&checkpoint_path(&a.work), &checkpoint_path(&other.work), &format!("the final checkpoint of the run that was {label}"));
        same_file(&a.out, &other.out, &format!("the model file of the run that was {label}"));
    }

    // two batches per optimizer step: a step that starts in one epoch and ends in the next
    let mut plan2 = micro_plan(258, 10);
    plan2.accum = 2;
    let d1 = job(&tmp, "d1", &text, plan2.clone());
    done(go(&d1).0);
    let mut d2 = job(&tmp, "d2", &text, plan2);
    assert!(matches!(go_until(&d2, 7), Ok(RunEnd::Interrupted { step: 7, .. })));
    d2.resume = true;
    done(go(&d2).0);
    same_file(&checkpoint_path(&d1.work), &checkpoint_path(&d2.work), "the final checkpoint with two batches per step");
    same_file(&d1.out, &d2.out, "the model file with two batches per step");
}

/// The greedy sample is the argmax walk written again here, the drawn sample depends on its seed and on nothing else (the same
/// call twice gives the same text), and a sample never leaves the vocabulary or the asked length. Catches plants 8 and 12.
#[test]
fn a72_tx_samples_are_deterministic() {
    let vocab = Vocab::from_merges(Vec::new()).unwrap();
    let m = noisy_model(micro_cfg(258, 16, true, false), 91);
    let (bos, eos) = (vocab.bos(), vocab.eos());

    // the reference: one forward per token, the first of the largest logits
    let mut seq = vec![bos];
    while seq.len() <= 10 {
        let logits = m.forward(&seq).logits;
        let row = &logits[(seq.len() - 1) * 258..];
        let top = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let id = row.iter().position(|&x| x == top).unwrap() as u32;
        if id == eos || id == bos {
            break;
        }
        seq.push(id);
    }
    let greedy = sample_ids(&m, bos, eos, 10, Pick::Greedy);
    assert_eq!(greedy, seq[1..].to_vec(), "the greedy sample is not the most likely token at every step");
    assert!(!greedy.is_empty(), "the test model ends its text at once: the test proves nothing, change its seed");

    let pick = |seed: u64| Pick::Seeded { seed, temperature: 0.8, top_k: 40 };
    let s1 = sample_ids(&m, bos, eos, 10, pick(5));
    assert_eq!(s1, sample_ids(&m, bos, eos, 10, pick(5)), "the same seed must give the same sample");
    assert!(s1.len() <= 10 && s1.iter().all(|&t| (t as usize) < 258 && t != bos && t != eos));
    let distinct: std::collections::HashSet<Vec<u32>> = (0..8u64).map(|k| sample_ids(&m, bos, eos, 10, pick(100 + k))).collect();
    assert!(distinct.len() >= 2, "eight seeds gave one and the same sample: the seed is not used");
    // one candidate only is the greedy choice, whatever the seed
    assert_eq!(sample_ids(&m, bos, eos, 10, Pick::Seeded { seed: 9, temperature: 0.8, top_k: 1 }), greedy);

    // the texts of a step: the same step twice is the same pair, and the seed of a step is a function of (seed, step) only
    let a = sample_texts(&m, &vocab, 10, 5, 100);
    let b = sample_texts(&m, &vocab, 10, 5, 100);
    assert_eq!(a, b, "the sample of a step must not depend on what was sampled before");
    assert_eq!(sample_seed(5, 100), sample_seed(5, 100));
    assert_ne!(sample_seed(5, 100), sample_seed(5, 200));
    assert_ne!(sample_seed(5, 100), sample_seed(6, 100));
}

/// A checkpoint that was damaged or cut is refused in plain English and the run does NOT start again from zero in its place;
/// with the checkpoint put back the same job resumes. Also: nothing to resume, a folder that already has a run, another number of
/// steps, another seed. Catches plant 9.
#[test]
fn a72_tx_damaged_checkpoint_is_refused() {
    let tmp = Tmp::new("damage");
    let text = write_text(&tmp, TEXT_SHORT);
    let mut s = job(&tmp, "a", &text, micro_plan(258, 8));

    s.resume = true;
    assert!(go(&s).0.unwrap_err().contains("no run to resume"));
    s.resume = false;
    assert!(matches!(go_until(&s, 4), Ok(RunEnd::Interrupted { step: 4, .. })));
    let ckpt = checkpoint_path(&s.work);
    let good = std::fs::read(&ckpt).unwrap();

    // a new run must not overwrite the one that is there
    assert!(go(&s).0.unwrap_err().contains("--resume"));
    s.resume = true;

    let mut flipped = good.clone();
    let at = flipped.len() / 2;
    flipped[at] ^= 0x40;
    std::fs::write(&ckpt, &flipped).unwrap();
    let e = go(&s).0.expect_err("a damaged checkpoint must be refused");
    assert!(e.contains("checkpoint"), "the message does not name the checkpoint: {e}");
    assert!(!s.out.exists(), "a refused resume must not write a model");
    assert_eq!(std::fs::read(&ckpt).unwrap(), flipped, "a refused resume must not touch the checkpoint");

    std::fs::write(&ckpt, &good[..good.len() / 3]).unwrap();
    let e = go(&s).0.expect_err("a cut checkpoint must be refused");
    assert!(e.contains("checkpoint"), "the message does not name the checkpoint: {e}");

    std::fs::write(&ckpt, &good).unwrap();
    let mut other = s.clone();
    other.steps = 9;
    assert!(go(&other).0.unwrap_err().contains("steps"));
    let mut other = s.clone();
    other.seed = 2;
    assert!(go(&other).0.unwrap_err().contains("other settings"));

    let d = done(go(&s).0);
    assert_eq!(d.steps, 8);
}

/// A text that is missing, empty, a folder, a few bytes or only white space gives a plain English error, never a panic; so does
/// an output file that already exists.
#[test]
fn a72_tx_bad_texts_give_plain_errors() {
    let tmp = Tmp::new("bad");
    let plan = || micro_plan(258, 4);
    let err = |name: &str, text: &Path| go(&job(&tmp, name, text, plan())).0.expect_err("a refusal");

    assert!(err("missing", &tmp.path("nothing.txt")).contains("cannot open the text file"));
    let empty = tmp.path("empty.txt");
    std::fs::write(&empty, b"").unwrap();
    assert!(err("empty", &empty).contains("empty"));
    assert!(err("folder", &tmp.0).contains("must be a file"));
    let short = tmp.path("short.txt");
    std::fs::write(&short, "Hi.").unwrap();
    assert!(err("short", &short).contains("too short"));
    let blank = tmp.path("blank.txt");
    std::fs::write(&blank, "  \n\n \t \n").unwrap();
    assert!(err("blank", &blank).contains("too short"));
    // bytes that are not UTF-8, and no line end at all: still a text for the trainer (it works on bytes), but too short here
    let raw = tmp.path("raw.txt");
    std::fs::write(&raw, [0xFFu8, 0xFE, 0x00, 0x80, 0x41]).unwrap();
    assert!(err("raw", &raw).contains("too short"));

    let text = write_text(&tmp, TEXT_SHORT);
    let s = job(&tmp, "exists", &text, plan());
    std::fs::write(&s.out, b"something").unwrap();
    assert!(go(&s).0.unwrap_err().contains("already exists"));
    assert_eq!(std::fs::read(&s.out).unwrap(), b"something", "an existing file must not be touched");

    // a plan that makes no sense
    let mut p = plan();
    p.batch = 0;
    assert!(go(&job(&tmp, "plan", &text, p)).0.is_err());
}

/// The job travels to the child as JSON and comes back the same; the lines of the child decode to what was encoded; a loss that
/// is not a number travels as null; anything else is refused without a panic.
#[test]
fn a72_tx_job_and_child_lines_round_trip() {
    let mut s = Spec::new(Path::new("/data/story.txt"), Path::new("/data/story.gguf.tinytrain"), Path::new("/data/story.gguf"), Plan::small());
    s.steps = 77;
    s.seed = 9;
    s.resume = true;
    s.f16 = true;
    s.max_seconds = 600;
    s.min_free_mb = 2048;
    s.threads = 2;
    assert_eq!(spec_from_json(&spec_to_json(&s)).unwrap(), s);
    let custom = Spec::new(Path::new("a"), Path::new("b"), Path::new("c"), micro_plan(258, 4));
    assert!(spec_from_json(&spec_to_json(&custom)).is_err(), "only the named sizes travel to the child");
    assert!(spec_from_json(&serde_json::json!({ "v": 2 })).is_err());
    assert!(spec_from_json(&serde_json::json!({ "v": 1, "size": "tiny", "text": "", "work": "w", "out": "o", "steps": 1, "seed": 1 })).is_err());

    let ups = [
        Update::Phase { phase: "tokenizing", done: 5, total: 9 },
        Update::Step(StepInfo { step: 3, total: 10, loss: 2.5, heldout: Some(2.75), lr: 0.5, grad_norm: 1.25, tokens_per_s: 1000.0, eta_s: 12.5 }),
        Update::Step(StepInfo { step: 4, total: 10, loss: 2.25, heldout: None, lr: 0.25, grad_norm: 0.5, tokens_per_s: 900.0, eta_s: 10.0 }),
        Update::Sample { step: 4, greedy: "the cat\nsat".to_string(), sampled: "a \"dog\" \u{e9}".to_string() },
    ];
    for u in &ups {
        let line = encode_update(u);
        assert!(!line.contains('\n'), "one update is one line");
        assert_eq!(decode_event(&line), Ok(Event::Update(u.clone())), "{line}");
    }
    let ends = [
        End::Done(Done { steps: 10, loss: 1.5, heldout: Some(1.75), out: PathBuf::from("/data/story.gguf"), params: 123, bytes: 4567, vocab: 300 }),
        End::Interrupted { step: 6, reason: "time limit" },
        End::Interrupted { step: 6, reason: "low memory" },
        End::Interrupted { step: 6, reason: "cancelled" },
        End::Error("the text file is empty".to_string()),
    ];
    for e in &ends {
        assert_eq!(decode_event(&encode_end(e)), Ok(Event::End(e.clone())));
    }
    // a run that was complete when it was resumed did no step: its last loss is not a number
    let line = encode_end(&End::Done(Done { steps: 10, loss: f64::NAN, heldout: None, out: PathBuf::from("x.gguf"), params: 1, bytes: 2, vocab: 258 }));
    match decode_event(&line) {
        Ok(Event::End(End::Done(d))) => assert!(d.loss.is_nan() && d.heldout.is_none() && d.steps == 10),
        other => panic!("{line} decoded to {other:?}"),
    }
    for bad in ["", "hello", "[1,2]", "{\"v\":2,\"t\":\"step\"}", "{\"v\":1,\"t\":\"step\"}", "{\"v\":1,\"t\":\"end\",\"kind\":\"what\"}", "{\"v\":1}"] {
        assert!(decode_event(bad).is_err(), "{bad:?} must not decode");
    }
}

/// The two named sizes: both loaders accept the shape, the parameter counts are the ones the help text names, and the arithmetic
/// of the time and of the memory gives "a few minutes" for tiny and "about a day" for small on two cores.
#[test]
fn a72_tx_presets_are_what_the_help_says() {
    let (tiny, small) = (Plan::tiny(), Plan::small());
    for p in [&tiny, &small] {
        let c = p.model_cfg(p.vocab_size);
        c.engine_loadable().unwrap_or_else(|e| panic!("{}: {e}", p.name));
        llama_cpp_loadable(&c).unwrap_or_else(|e| panic!("{}: {e}", p.name));
        assert!(q8_ready(&c));
        assert_eq!(Plan::by_name(&p.name).as_ref(), Some(p));
        assert!(p.seq() == c.n_ctx && p.sample_tokens < c.n_ctx);
    }
    assert!(Plan::by_name("custom").is_none() && Plan::by_name("").is_none());
    let n_tiny = Layout::new(&tiny.model).n_params;
    let n_small = Layout::new(&small.model).n_params;
    eprintln!("  parameters: tiny {n_tiny}, small {n_small}");
    assert!((300_000..=400_000).contains(&n_tiny), "tiny has {n_tiny} parameters");
    assert!((10_000_000..=30_000_000).contains(&n_small), "small has {n_small} parameters");
    let (t_tiny, t_small) = (estimate_seconds(&tiny, tiny.steps, 2), estimate_seconds(&small, small.steps, 2));
    eprintln!("  estimated on 2 cores: tiny {t_tiny:.0} s, small {:.1} h", t_small / 3600.0);
    assert!((60.0..=600.0).contains(&t_tiny), "tiny is estimated at {t_tiny} s");
    assert!((6.0 * 3600.0..=72.0 * 3600.0).contains(&t_small), "small is estimated at {t_small} s");
    // more cores than gradient slots do not help: a slot is one thread
    assert_eq!(estimate_seconds(&tiny, 300, 64), estimate_seconds(&tiny, 300, tiny.grad_slots));
    assert!(estimate_memory(&tiny.model, tiny.grad_slots) < 256 << 20);
    let m_small = estimate_memory(&small.model, small.grad_slots);
    assert!(m_small > 512 << 20 && m_small < 2048 << 20, "small is estimated at {} MB", m_small >> 20);
    // the place in the data in one number
    for (e, c) in [(0u64, 0u64), (1, 12), (700, 4_000_000_000)] {
        assert_eq!(unpack_position(pack_position(e, c)), (e, c));
    }
}

/// REAL TEXT (the lead runs it from the built test executable; nothing is downloaded): trains a named size on a text file for a
/// number of steps, exports, loads the file in the own engine and prints the loss curve, the speed against the estimate, the
/// samples, the agreement of the logits and of the tokenizer.
///
/// `BURITI_TT_TEXT` = the text file; `BURITI_TT_OUT` = a folder for the work files and the model (files of an earlier run of this
/// test in it are replaced); `BURITI_TT_STEPS` (default 60: about half a minute for tiny by the estimate); `BURITI_TT_SIZE` (default
/// tiny); `BURITI_TT_F16=1` writes the matrices as F16.
#[test]
#[ignore]
fn a72_tx_real_text_file() {
    let text = PathBuf::from(std::env::var("BURITI_TT_TEXT").expect("set BURITI_TT_TEXT to a text file"));
    let dir = PathBuf::from(std::env::var("BURITI_TT_OUT").expect("set BURITI_TT_OUT to a folder for the work files"));
    let steps: u64 = std::env::var("BURITI_TT_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let size = std::env::var("BURITI_TT_SIZE").unwrap_or_else(|_| "tiny".to_string());
    let plan = Plan::by_name(&size).expect("BURITI_TT_SIZE is tiny or small");
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join(format!("tinytrain-{size}.gguf"));
    let work = dir.join(format!("tinytrain-{size}.work"));
    // the files of an earlier run of this test, and nothing else
    for f in [checkpoint_path(&work), stamp_path(&work), out.clone()] {
        let _ = std::fs::remove_file(f);
    }
    let mut spec = Spec::new(&text, &work, &out, plan);
    spec.steps = steps;
    spec.f16 = std::env::var("BURITI_TT_F16").is_ok_and(|v| v == "1");
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    println!("size {size}, {steps} steps; estimate {:.0} s on {cores} threads (arithmetic), memory {} MB", estimate_seconds(&spec.plan, steps, cores), estimate_memory(&spec.plan.model, spec.plan.grad_slots) >> 20);

    let t0 = std::time::Instant::now();
    let cancel = AtomicBool::new(false);
    let mut train_start: Option<std::time::Instant> = None;
    let mut curve: Vec<(u64, f64, Option<f64>, f64)> = Vec::new();
    let end = run(&spec, &cancel, &mut |u: &Update| match u {
        Update::Phase { phase, done, total } => {
            if *phase == "training" {
                train_start = Some(std::time::Instant::now());
            }
            println!("[{:7.1} s] {phase} {done}/{total}", t0.elapsed().as_secs_f64());
        }
        Update::Step(s) => {
            curve.push((s.step, s.loss, s.heldout, s.tokens_per_s));
            if s.step % 10 == 0 || s.step == s.total || s.step == 1 {
                println!("[{:7.1} s] step {}/{} loss {:.4} held-out {:?} lr {:.5} grad {:.3} {:.0} tokens/s", t0.elapsed().as_secs_f64(), s.step, s.total, s.loss, s.heldout, s.lr, s.grad_norm, s.tokens_per_s);
            }
        }
        Update::Sample { step, greedy, sampled } => {
            println!("sample at step {step}, most likely: {greedy:?}");
            println!("sample at step {step}, drawn:       {sampled:?}");
        }
    });
    let d = done(end);
    let train_secs = train_start.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    println!("done in {:.1} s ({train_secs:.1} s of training and export): {} parameters, vocabulary {}, file {} bytes, last loss {:.4}, held-out {:?}", t0.elapsed().as_secs_f64(), d.params, d.vocab, d.bytes, d.loss, d.heldout);
    println!("MEASURED {:.3} s per step; the estimate assumed {:.3} s per step", train_secs / steps.max(1) as f64, estimate_seconds(&spec.plan, 1, cores));
    println!("loss curve (step, loss): {:?}", curve.iter().filter(|c| c.0 % 5 == 0 || c.0 == 1).map(|c| (c.0, (c.1 * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
    assert!(curve.len() as u64 == steps && curve.iter().all(|c| c.1.is_finite()));
    let k = (curve.len() / 5).max(1);
    let (first, last) = (curve[..k].iter().map(|c| c.1).sum::<f64>() / k as f64, curve[curve.len() - k..].iter().map(|c| c.1).sum::<f64>() / k as f64);
    assert!(last < first, "the loss did not fall on the real text: {first:.3} then {last:.3}");

    let (t, vocab) = from_checkpoint(&spec, steps);
    let m = &t.model;
    // the tokenizer of the file against tinydata, on the beginning of the text
    {
        let bytes = std::fs::read(&text).unwrap();
        let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4000)]).into_owned();
        let g = crate::native::gguf::Gguf::open(&out).expect("the exported file opens");
        let tok = crate::native::Tokenizer::from_gguf(&g).expect("the engine reads the tokenizer of the file");
        let mut lines = 0;
        for line in head.lines().filter(|l| !l.trim().is_empty()) {
            assert_eq!(tok.encode_plain(line), vocab.encode(line.as_bytes()), "the engine tokenizes {line:?} differently");
            lines += 1;
        }
        println!("tokenizer: {lines} lines of the text give the same ids in the engine and in tinydata");
    }
    // the logits of the engine against the trainer's on real tokens, as far as every router decision is clear
    let mut f = TokenFile::open(&tokens_path(&work), &vocab).unwrap();
    let n = (m.cfg.n_ctx.min(24) as u64).min(f.len(Split::Train)) as usize;
    let mut tk = Vec::new();
    f.read(Split::Train, 0, n, &mut tk).unwrap();
    let gaps = m.forward(&tk).router_gaps();
    let clear = gaps.iter().position(|&g| g < 0.01).unwrap_or(tk.len());
    println!("router: the first {clear} of {} real tokens have clear decisions (smallest gap {:.4})", tk.len(), gaps.iter().cloned().fold(f64::INFINITY, f64::min));
    if clear >= 4 {
        let share = worst_share(m, &out, &tk[..clear]);
        let bound = if spec.f16 { 0.04 } else { 0.02 };
        println!("logits: largest difference between the engine reading the file and the trainer, as a share of the largest logit: {share:.2e} (bound {bound})");
        assert!(share <= bound, "the engine reading the exported file differs from the trainer by {share:e}");
    } else {
        println!("logits: NOT compared (a router decision too close to a tie in the first tokens); run again with another number of steps");
    }
    // text written by the ENGINE from the file, greedy, beside the trainer's own greedy sample
    let mut seq = vec![vocab.bos()];
    for _ in 0..spec.plan.sample_tokens.min(m.cfg.n_ctx - 1) {
        let logits = engine_logits(&out, &seq, m.cfg.n_ctx);
        let row = logits.last().unwrap();
        let top = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let id = row.iter().position(|&x| x == top).unwrap() as u32;
        if id == vocab.eos() || id == vocab.bos() {
            break;
        }
        seq.push(id);
    }
    println!("engine, most likely:  {:?}", String::from_utf8_lossy(&vocab.decode(&seq[1..])));
    println!("trainer, most likely: {:?}", String::from_utf8_lossy(&vocab.decode(&sample_ids(m, vocab.bos(), vocab.eos(), spec.plan.sample_tokens, Pick::Greedy))));
    println!("model file: {}", out.display());
}

/// REAL FILE, the Q8_0 copy for llama.cpp (the lead may not run llama.cpp on an F16 file on the development laptop): the project's
/// own quantizer writes `<name>-q8_0.gguf` beside an exported F32 file, with no float fallback for the two named sizes
/// (`export::q8_ready`), and the own engine loads the copy and stays close to the F32 file.
///
/// `BURITI_TT_GGUF` = the F32 file written by `buriti tinytrain` or by `a72_tx_real_text_file`.
#[test]
#[ignore]
fn a72_tx_real_q8_copy() {
    let input = PathBuf::from(std::env::var("BURITI_TT_GGUF").expect("set BURITI_TT_GGUF to an exported F32 file"));
    let stem = input.file_stem().unwrap().to_string_lossy().to_string();
    let output = input.with_file_name(format!("{stem}-q8_0.gguf"));
    let _ = std::fs::remove_file(&output);
    let rep = crate::quantize::run(&input, &output, crate::quantize::QType::Q8_0, &crate::quantize::Options::default()).expect("the quantizer reads the exported file");
    println!("quantized: {} -> {} bytes, {} tensors converted, {} copied, {} fallbacks, warnings {:?}", rep.input_bytes, rep.output_bytes, rep.converted, rep.copied, rep.fallbacks, rep.warnings);
    let (n_ctx, kinds) = {
        let g = crate::native::gguf::Gguf::open(&output).expect("the Q8_0 file opens");
        let mut kinds: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for info in g.tensors.values() {
            *kinds.entry(format!("{:?}", crate::native::gguf::Gguf::dtype_of(info))).or_insert(0) += 1;
        }
        (g.u64("deepseek2.context_length").unwrap() as usize, kinds)
    };
    println!("tensor types of the copy: {kinds:?}");
    assert_eq!(rep.fallbacks, 0, "a matrix fell back to a float type: the copy is not a pure Q8_0 + F32 file");
    assert!(!kinds.keys().any(|k| k.contains("F16")), "the copy has F16 tensors: do not give it to llama.cpp on the laptop");
    // the engine on both files, the same 12 byte tokens
    let tk: Vec<u32> = (0..12u32).map(|i| (i * 37 + 11) % 256).collect();
    let (a, b) = (engine_logits(&input, &tk, n_ctx), engine_logits(&output, &tk, n_ctx));
    let mut worst = 0f64;
    let mut same_top = 0;
    for (x, y) in a.iter().zip(&b) {
        let big = x.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
        let d = x.iter().zip(y).fold(0f64, |m, (p, q)| m.max((*p as f64 - *q as f64).abs()));
        worst = worst.max(d / big.max(1e-9));
        let top = |r: &Vec<f32>| r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if x.iter().position(|v| *v == top(x)) == y.iter().position(|v| *v == top(y)) {
            same_top += 1;
        }
    }
    println!("own engine, Q8_0 against F32: largest difference {worst:.2e} of the largest logit; same first choice at {same_top} of {} positions", tk.len());
    println!("Q8_0 file: {}", output.display());
}
