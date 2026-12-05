//! Attention of gpt-oss, f32 reference (single head and the grouped-query layer around it).
//!
//! Differences from the attention the engine already has: (1) every head owns a learned scalar, the SINK, that joins the
//! softmax as one extra logit with no value vector (so the weights of the real keys add up to less than 1); it is added
//! AFTER the `1/sqrt(head_dim)` scale and is used as stored; (2) even layers (0, 2, ...) attend only to the last
//! `window` = 128 positions INCLUDING the current one, odd layers to everything; (3) Q, K, V and the output projection have
//! biases (not handled here, they are plain additions).
//!
//! Source: ggml-cpu/ops.cpp `ggml_compute_forward_soft_max_f32` (sinks: `max = MAX(max, sk[h])`, `sum += expf(sk[h] - max)`),
//! `llama_hparams::is_masked_swa` (masked when `pos_query - pos_key >= n_swa`), `set_swa_pattern`.

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// One head. `q` is the query of the LAST position; `keys` and `values` hold `n_pos` rows (positions 0..n_pos, row-major,
/// `q.len()` and `values.len() / n_pos` columns). `window == 0` means full attention. Returns the attention output.
pub(crate) fn attn_head_with_sink(q: &[f32], keys: &[f32], values: &[f32], n_pos: usize, sink: f32, scale: f32, window: usize) -> Vec<f32> {
    let d = q.len();
    assert!(n_pos >= 1 && keys.len() == n_pos * d && values.len() % n_pos == 0, "attn_head_with_sink: bad shapes");
    let dv = values.len() / n_pos;
    let pos = n_pos - 1;
    let t0 = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
    let logits: Vec<f32> = (t0..=pos).map(|t| scale * dot(q, &keys[t * d..(t + 1) * d])).collect();
    let m = logits.iter().copied().fold(sink, f32::max);
    let e: Vec<f32> = logits.iter().map(|l| (l - m).exp()).collect();
    let den: f32 = e.iter().sum::<f32>() + (sink - m).exp();
    let mut out = vec![0.0f32; dv];
    for (j, w) in e.iter().enumerate() {
        let row = &values[(t0 + j) * dv..(t0 + j + 1) * dv];
        for (o, v) in out.iter_mut().zip(row) {
            *o += w / den * v;
        }
    }
    out
}

/// Layer-level attention for the last position: `q` = `n_head * d`, caches = `n_pos * n_kv * d` (position-major, then
/// KV head), `sinks` = `n_head`. Head `h` reads KV head `h / (n_head / n_kv)` (grouped-query attention). Output `n_head * d`.
pub(crate) fn gqa_attention_ref(q: &[f32], keys: &[f32], values: &[f32], sinks: &[f32], n_pos: usize, n_head: usize, n_kv: usize, d: usize, scale: f32, window: usize) -> Vec<f32> {
    assert!(n_kv > 0 && n_head % n_kv == 0 && q.len() == n_head * d && sinks.len() == n_head, "gqa_attention_ref: bad shapes");
    assert!(keys.len() == n_pos * n_kv * d && values.len() == n_pos * n_kv * d, "gqa_attention_ref: bad cache size");
    let group = n_head / n_kv;
    let mut out = Vec::with_capacity(n_head * d);
    for h in 0..n_head {
        let kv = h / group;
        // gather this KV head's rows
        let kh: Vec<f32> = (0..n_pos).flat_map(|t| keys[(t * n_kv + kv) * d..(t * n_kv + kv + 1) * d].iter().copied()).collect();
        let vh: Vec<f32> = (0..n_pos).flat_map(|t| values[(t * n_kv + kv) * d..(t * n_kv + kv + 1) * d].iter().copied()).collect();
        out.extend(attn_head_with_sink(&q[h * d..(h + 1) * d], &kh, &vh, n_pos, sinks[h], scale, window));
    }
    out
}

/// Engine version of the sink attention for ONE KV group (the `group` query heads that share KV head `g`), over the f16
/// cache, with the same argument conventions as `vmath::attend_group`: `kc`/`vc` start at the first visible position, `pos`
/// is the position of the query RELATIVE to that start (it sees 0..=pos), `sinks` are the `group` sink logits of these heads.
/// Plain scalar code on purpose: the one-token and the batch path call it, so they agree bit for bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_group_sinks(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, sinks: &[f32], scores: &mut [f32], out: &mut [f32]) {
    use crate::native::quant::f16_to_f32;
    let np = pos + 1;
    assert!(hd <= 256 && sinks.len() >= group && q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * np);
    assert!(kc.len() >= pos * kv_dim + (g + 1) * hd && vc.len() >= pos * kv_dim + (g + 1) * hd);
    let mut buf = [0f32; 256];
    for t in 0..np {
        for (b, &k) in buf[..hd].iter_mut().zip(&kc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(k);
        }
        for j in 0..group {
            let mut s = 0.0f32;
            for (a, b) in q[j * hd..(j + 1) * hd].iter().zip(&buf[..hd]) {
                s += a * b;
            }
            scores[j * np + t] = s * scale;
        }
    }
    out[..group * hd].fill(0.0);
    for j in 0..group {
        let sink = if super::planted(1) { -sinks[j] } else { sinks[j] };
        let sc = &mut scores[j * np..(j + 1) * np];
        let mut m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !super::planted(2) {
            m = m.max(sink);
        }
        let mut den = 0.0f32;
        for x in sc.iter_mut() {
            *x = (*x - m).exp();
            den += *x;
        }
        if !super::planted(2) {
            den += (sink - m).exp();
        }
        let inv = 1.0 / den;
        for x in sc.iter_mut() {
            *x *= inv;
        }
    }
    for t in 0..np {
        for (b, &v) in buf[..hd].iter_mut().zip(&vc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(v);
        }
        for j in 0..group {
            let p = scores[j * np + t];
            for (o, b) in out[j * hd..(j + 1) * hd].iter_mut().zip(&buf[..hd]) {
                *o += p * b;
            }
        }
    }
}

/// Layer `il` uses the sliding window when `il % 2 == 0` (`set_swa_pattern(2, dense_first = false)`): layer 0 is local.
pub(crate) fn layer_is_sliding(il: usize) -> bool {
    il % 2 == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f64) {
        assert!(((a as f64) - b).abs() <= 1e-5 * b.abs().max(1.0), "got {a}, expected {b}");
    }

    #[test]
    fn sink_takes_probability_mass_from_the_keys() {
        // q = 0: both key logits are 0. Values 1 and 3.
        let (k, v) = ([0.0f32, 0.0], [1.0f32, 3.0]);
        close(attn_head_with_sink(&[0.0], &k, &v, 2, 0.0, 1.0, 0)[0], 4.0 / 3.0); // 3 equal terms: (1 + 3) / 3
        close(attn_head_with_sink(&[0.0], &k, &v, 2, 2f32.ln(), 1.0, 0)[0], 1.0); // sink e^ln2 = 2: (1 + 3) / 4
        close(attn_head_with_sink(&[0.0], &k, &v, 2, 50.0, 1.0, 0)[0], 0.0); // a huge sink swallows everything
        close(attn_head_with_sink(&[0.0], &k, &v, 2, -50.0, 1.0, 0)[0], 2.0); // a very negative sink = plain softmax
    }

    #[test]
    fn scale_comes_before_the_sink() {
        // q = 2, keys 1 and 0, scale 0.5 -> logits 1 and 0; sink 0 (as stored, not scaled). weights e, 1 over e + 1 + 1.
        // (10 e + 20) / (e + 2) = 10 exactly.
        close(attn_head_with_sink(&[2.0], &[1.0, 0.0], &[10.0, 20.0], 2, 0.0, 0.5, 0)[0], 10.0);
        // had the sink been scaled too (sink 0 stays 0), use sink 1 to tell: den = e + 1 + e, out = (10 e + 20) / (2e + 1)
        let e = std::f64::consts::E;
        close(attn_head_with_sink(&[2.0], &[1.0, 0.0], &[10.0, 20.0], 2, 1.0, 0.5, 0)[0], (10.0 * e + 20.0) / (2.0 * e + 1.0));
    }

    #[test]
    fn sliding_window_counts_the_current_position() {
        let k = [0.0f32; 4];
        let v = [10.0f32, 20.0, 30.0, 40.0];
        close(attn_head_with_sink(&[0.0], &k, &v, 4, 0.0, 1.0, 2)[0], (30.0 + 40.0) / 3.0); // positions 2 and 3
        close(attn_head_with_sink(&[0.0], &k, &v, 4, 0.0, 1.0, 1)[0], 40.0 / 2.0); // the current one only
        close(attn_head_with_sink(&[0.0], &k, &v, 4, 0.0, 1.0, 128)[0], 100.0 / 5.0); // window larger than the context = full
        assert_eq!(attn_head_with_sink(&[0.0], &k, &v, 4, 0.0, 1.0, 4), attn_head_with_sink(&[0.0], &k, &v, 4, 0.0, 1.0, 0));
    }

    #[test]
    fn grouped_heads_share_a_kv_head_and_keep_their_own_sink() {
        // 4 heads, 2 KV heads, d = 1, 2 positions. KV head 0 holds values (1, 3), KV head 1 holds (5, 7); all logits 0.
        let (q, keys) = ([0.0f32; 4], [0.0f32; 4]);
        let values = [1.0f32, 5.0, 3.0, 7.0]; // position-major: (t0: kv0 1, kv1 5), (t1: kv0 3, kv1 7)
        let sinks = [0.0f32, 2f32.ln(), 0.0, 2f32.ln()];
        let o = gqa_attention_ref(&q, &keys, &values, &sinks, 2, 4, 2, 1, 1.0, 0);
        close(o[0], 4.0 / 3.0);
        close(o[1], 4.0 / 4.0);
        close(o[2], 12.0 / 3.0);
        close(o[3], 12.0 / 4.0);
    }

    #[test]
    fn even_layers_are_the_sliding_ones() {
        assert!(layer_is_sliding(0) && !layer_is_sliding(1) && layer_is_sliding(22) && !layer_is_sliding(23));
        assert_eq!((0..24).filter(|&l| layer_is_sliding(l)).count(), 12);
    }
}
