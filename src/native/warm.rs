//! Prefix warm-up (D269): some chat templates write a long fixed text before EVERY conversation (GigaChat 3.1: a Russian
//! "developer system" message of about 1,100 tokens). The KV reuse of `run` already keeps that prefix between requests of a
//! loaded model, so it is paid ONCE per model load; but that one time is the first answer of the session, minutes long on a weak
//! computer. This module computes the prefix in the background right after the model is loaded, so it overlaps with the time the
//! user needs to open the chat and type.
//!
//! The warm-up writes only what `run` would have written for the same tokens (same `forward_batch_embd`, same GPU `prefill_part`,
//! same `reusable_prefix` bookkeeping), so a request that arrives later reuses it exactly like a previous request's prefix. It never
//! blocks a request for long: it works in short steps and gives the session lock away between them; if a request has already moved
//! the session away from the prefix, it stops.

use super::*;
use std::path::PathBuf;

#[cfg(test)]
thread_local! {
    /// Only for the test with teeth: every step of the warm-up writes its tokens one position too late.
    pub(super) static PLANT_WARM_SHIFT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A prefix shorter than this is not worth a background job (the usual system texts are 10 to 60 tokens).
pub(super) const MIN_WARM_TOKENS: usize = 256;
/// Tokens computed per step while the session lock is held.
const STEP_TOKENS: usize = 64;

/// The tokens that EVERY chat of this model starts with: the common prefix of the prompts of two chats whose user text starts with
/// different characters. A prompt that does not start the same way simply reuses less (the reuse compares tokens), so a wrong guess
/// here costs time, never correctness.
pub(super) fn fixed_chat_prefix(model: &Model, thinking: bool) -> Vec<u32> {
    let mk = |t: &str| model.tok.chat_prompt_think(&[ChatMsg { role: "user".into(), content: t.into() }], None, thinking);
    let a = mk("alpha question");
    let b = mk("Zulu question");
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    a[..n].to_vec()
}

/// What happened (for the log and for the tests).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Warm {
    /// This many tokens of the prefix are now in the session cache.
    Done(usize),
    /// A request (or a cancel) came first: nothing more was written.
    Interrupted(usize),
    /// Not done on purpose (short prefix, recurrent state, sliding buffer).
    Skipped(&'static str),
}

/// Computes `prefix` in `sess` in short steps. `with_session` runs one step under the session lock (the caller locks the mutex there
/// and releases it afterwards); `cancelled` is asked before every step.
pub(super) fn warm_prefix(model: &Model, gpu: Option<&Gpu>, prefix: &[u32], mut with_session: impl FnMut(&mut dyn FnMut(&mut Session)), cancelled: &dyn Fn() -> bool) -> Warm {
    if prefix.len() < MIN_WARM_TOKENS {
        return Warm::Skipped("prefix too short");
    }
    // The last token of a prompt is always recomputed (`reusable_prefix`), so the prefix is stored without its last token only when a
    // prompt equals the prefix; a real prompt is longer. Warm the whole prefix.
    let mut done = 0usize;
    let mut result: Option<Warm> = None;
    loop {
        if cancelled() {
            return Warm::Interrupted(done);
        }
        let mut finished = false;
        with_session(&mut |sess: &mut Session| {
            sess.set_adapters(None); // the fixed prefix is computed with the adapters of the settings
            if sess.rec.is_some() {
                result = Some(Warm::Skipped("recurrent state"));
                return;
            }
            if sess.ds41.is_some() {
                result = Some(Warm::Skipped("DeepSeek-V4.1 state"));
                return;
            }
            if sess.g4_window != 0 {
                result = Some(Warm::Skipped("sliding buffer"));
                return;
            }
            if done == 0 {
                if sess.lora_key != model.lora_key() {
                    sess.tokens.clear();
                    sess.img_key = 0;
                    sess.lora_key = model.lora_key();
                }
                // the same bookkeeping as a request: owner check and the tokens already cached (a request that ran first keeps its part)
                let mut probe = prefix.to_vec();
                probe.push(u32::MAX); // `reusable_prefix` keeps one token to recompute: with a longer probe the whole prefix counts
                let common = reusable_prefix(sess, &probe, gpu.is_some(), None);
                done = common;
            } else if sess.tokens.len() != done || sess.tokens[..] != prefix[..done] || (sess.lora_key != model.lora_key() && !super::lora::plant70(7)) {
                // a request used the session in between: stop here, its prefill continues from what is common
                result = Some(Warm::Interrupted(done));
                return;
            }
            if done >= prefix.len() {
                finished = true;
                return;
            }
            let end = (done + STEP_TOKENS).min(prefix.len());
            #[cfg(feature = "gpu")]
            if let Some(g) = gpu {
                let end = (done + STEP_TOKENS.min(g.prefill_capacity())).min(prefix.len());
                match gpu_run::prefill(model, g, sess, &prefix[..end], done, false, &|| false) {
                    Ok(at) => done = at,
                    Err(_) => {
                        sess.tokens.clear(); // the GPU cache may be half written
                        result = Some(Warm::Interrupted(done));
                    }
                }
                finished = done >= prefix.len();
                return;
            }
            #[cfg(test)]
            let at = done + usize::from(PLANT_WARM_SHIFT.with(|c| c.get()));
            #[cfg(not(test))]
            let at = done;
            model.forward_batch_embd(sess, &prefix[done..end], &[], at, false);
            sess.tokens.extend_from_slice(&prefix[done..end]);
            done = end;
            finished = done >= prefix.len();
        });
        if let Some(r) = result.take() {
            return r;
        }
        if finished {
            return Warm::Done(done);
        }
        // let a waiting request take the lock (a std mutex is not fair)
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// Starts the warm-up of a loaded model on its own thread (called once, right after the model became ready). Does nothing for a
/// model whose chats start with a short text. With a `site`, the prefix is first looked up on disk (D272) and saved there when done.
pub(super) fn spawn(l: Arc<Loaded>, epoch: Arc<AtomicU64>, my_epoch: u64, site: Option<prefix_cache::PrefixSite>) {
    if std::env::var_os("BURITI_NO_WARM").is_some() {
        return;
    }
    let _ = std::thread::Builder::new().name("buriti-warm".into()).spawn(move || {
        let prefix = fixed_chat_prefix(&l.model, true);
        if prefix.len() < MIN_WARM_TOKENS {
            return;
        }
        let t0 = Instant::now();
        let lock = || l.session.lock().unwrap_or_else(|e| e.into_inner());
        // the key of the file: CPU sessions only (a GPU keeps its cache in video memory)
        let disk: Option<(PathBuf, String)> = match site {
            Some(s) if l.gpu.is_none() && !prefix_cache::disabled() => {
                let ctx = lock().ctx();
                prefix_cache::model_identity(&s.model_file).map(|id| (s.dir, prefix_cache::make_key(&id, ctx, l.model.lora_key(), &l.model.prefix_arch(), &prefix)))
            }
            _ => None,
        };
        if let Some((dir, key)) = &disk {
            let plan = prefix_cache::plan(&lock());
            if let Some(rows) = plan {
                // the file is read and checked WITHOUT the session lock; only the copy into the session holds it
                match prefix_cache::read_verified(dir, key, &prefix, &rows) {
                    Ok(Some(data)) => match prefix_cache::apply(&mut lock(), &rows, &prefix, &data, l.model.lora_key()) {
                        prefix_cache::Restore::Restored(n) => {
                            eprintln!("[native] fixed chat prefix of {n} tokens restored from the disk cache in {:.1}s", t0.elapsed().as_secs_f32());
                            return;
                        }
                        prefix_cache::Restore::Skipped(why) => eprintln!("[native] prefix cache file not used: {why}"),
                    },
                    Ok(None) => {}
                    Err(why) => eprintln!("[native] prefix cache file ignored: {why}"),
                }
            }
        }
        let r = warm_prefix(
            &l.model,
            l.gpu.as_ref(),
            &prefix,
            |f| {
                let mut s = lock();
                f(&mut s);
            },
            &|| epoch.load(Ordering::SeqCst) != my_epoch,
        );
        eprintln!("[native] fixed chat prefix of {} tokens: {:?} in {:.1}s", prefix.len(), r, t0.elapsed().as_secs_f32());
        if let (Warm::Done(n), Some((dir, key))) = (&r, &disk) {
            // one short step under the lock (copy the bytes), then the file is written without it
            let snap = {
                let s = lock();
                if s.tokens.len() >= *n && s.tokens[..*n] == prefix[..*n] && s.lora_key == l.model.lora_key() {
                    prefix_cache::snapshot(&s, *n)
                } else {
                    Err("a request moved the session before the save")
                }
            };
            match snap {
                Ok(s) => match prefix_cache::write_snapshot(dir, key, &s) {
                    Ok(prefix_cache::Save::Written(b)) => eprintln!("[native] fixed chat prefix saved to the disk cache ({} MiB)", b >> 20),
                    Ok(prefix_cache::Save::Skipped(why)) => eprintln!("[native] fixed chat prefix not saved: {why}"),
                    Err(e) => eprintln!("[native] fixed chat prefix not saved: {e}"),
                },
                Err(why) => eprintln!("[native] fixed chat prefix not saved: {why}"),
            }
        }
    });
}
