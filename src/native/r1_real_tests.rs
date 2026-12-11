//! DeepSeek-R1 distills on a REAL file (R1-0528-Qwen3-8B, R1-Distill-Qwen-7B): chat prompt ids, three greedy answers (English, Portuguese, a
//! small sum) with the `<think>` handling of the stream, speed, and `batch == token by token` bit-identity on the real weights.
//! Ignored (needs a 5 GB file): `BURITI_TEST_MODEL=<file.gguf> cargo test --bin buriti r1_real -- --ignored --nocapture`
//! Optional: `BURITI_TEST_NGEN` (default 160 new tokens per prompt), `BURITI_FLOAT_ACT=1` (float activations, the exact reference of D39).
use super::*;
use crate::engine::ChatMsg;

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32
}

#[test]
#[ignore]
fn r1_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let n_gen: usize = std::env::var("BURITI_TEST_NGEN").ok().and_then(|v| v.parse().ok()).unwrap_or(160);
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    println!("R1 loaded in {:.0} s; n_ctx_train {}, rope_mscale {:.6}, n_rot {}", t0.elapsed().as_secs_f64(), m.cfg.n_ctx_train, m.cfg.rope_mscale, m.cfg.n_rot);

    // 1. batch prefill == token by token on the real weights, on the longest prompt (chat prompt with a system message and a thinking turn)
    let long = [
        msg("system", "You are a careful assistant."),
        msg("user", "What is 17 * 23? Think briefly."),
        msg("assistant", "<think>17*23 = 391</think>\n\n391"),
        msg("user", "And divided by 17?"),
    ];
    let ids = m.tok.chat_prompt(&long);
    println!("PROMPT_IDS {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("PROMPT_TEXT {:?}", m.tok.render_all(&ids));
    let mut a = m.new_session(512);
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i == ids.len() - 1);
    }
    let mut b = m.new_session(512);
    let cut = [ids.len() / 3, ids.len() / 3 + 9.min(ids.len() / 3), ids.len()];
    let mut i = 0;
    for hi in cut {
        m.forward_batch(&mut b, &ids[i..hi], i, hi == ids.len());
        i = hi;
    }
    assert!(a.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    // the KV bytes are checked by `new_arch_real` (same file, BURITI_TEST_MODEL): its module can see the private cache
    println!("BATCH_EQ ok: logits identical over {} tokens", ids.len());

    // 2. three greedy answers
    let asks = ["What is the capital of France? Answer in one short sentence.", "Qual e a capital do Brasil? Responda em uma frase curta.", "What is 12 + 29? Be brief."];
    for ask in asks {
        let ids = m.tok.chat_prompt(&[msg("user", ask)]);
        let mut s = m.new_session(ids.len() + n_gen + 8);
        let t1 = std::time::Instant::now();
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let pre = t1.elapsed().as_secs_f64();
        let t2 = std::time::Instant::now();
        let (mut pos, mut out, mut n_out, mut stopped) = (ids.len(), Vec::new(), 0usize, false);
        for _ in 0..n_gen {
            let next = argmax(&s.logits);
            if m.tok.eos.contains(&next) {
                stopped = true;
                break;
            }
            out.extend(m.tok.token_bytes(next));
            n_out += 1;
            m.forward(&mut s, next, pos, true);
            pos += 1;
        }
        let gen = t2.elapsed().as_secs_f64();
        let text = String::from_utf8_lossy(&out).into_owned();
        println!("ASK {ask:?}");
        println!("PROMPT_END {:?}", m.tok.render_all(&ids[ids.len().saturating_sub(4)..]));
        println!("REPLY ({n_out} tokens, stopped at EOS: {stopped}) {text:?}");
        println!("SPEED prefill {} tokens in {pre:.1} s ({:.1} tok/s); generation {n_out} tokens in {gen:.1} s ({:.2} tok/s)  [one run, this machine is noisy]", ids.len(), ids.len() as f64 / pre, n_out as f64 / gen);
        println!("THINK open={} close={}", text.contains("<think>") || ids_end_in_think(&m, &ids), text.contains("</think>"));
    }
}

/// The January template ends the prompt with `<think>` + newline (the model continues inside it); the R1-0528 one does not.
fn ids_end_in_think(m: &Model, ids: &[u32]) -> bool {
    m.tok.render_all(&ids[ids.len().saturating_sub(3)..]).contains("<think>")
}
