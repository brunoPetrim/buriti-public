//! Continuous batching, the model side: ONE decode token for each of several independent sessions in a single forward pass
//! (every weight matrix is read once for all of them). The coordination of the requests lives in `batch.rs`.
//!
//! Child module of `model.rs` (same pattern as `qwen35.rs`) so that it sees the private fields of `Model` and `Session`.
//!
//! THE RULE: the logits and the KV rows a session gets here are BIT-IDENTICAL to what `Model::forward` gives it alone. That
//! holds because every operation is per token (norms, RoPE, activation quantisation, element-wise functions), the matrix
//! kernels give the same bits for 1, 4 and 8 activations (CLAUDE.md principle 1), and the attention of token i reads only
//! the KV cache of session i. `multi_tests.rs` asserts it bit for bit. Sessions with different LoRA adapters may share a pass (a70): the
//! base product is common and every row gets the branches of its own set (`lora_rows`).

use super::*;

/// Test-only planted bugs (CLAUDE.md principle 3), applied only to the model whose address is in `PLANT_MODEL`.
#[cfg(test)]
pub(crate) static PLANT_MODEL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// 1 = the attention of token i reads the KV cache of session i + 1; 2 = the logits of session i go to session i + 1;
/// 3 = RoPE of token i uses the position of token i + 1; 4 = the K/V of token i is stored in session i + 1.
#[cfg(test)]
pub(crate) static PLANT_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl Model {
    /// Can the decode tokens of several sessions of this model share one forward pass? The plain decoder only: StarCoder2,
    /// Qwen3.5 (per-session recurrent state) and gpt-oss have their own passes, and the Mixture-of-Experts models keep the
    /// one-token path (their identity with `forward` is not covered by a test yet).
    pub(crate) fn multi_supported(&self) -> bool {
        self.sc2.is_none() && self.q35.is_none() && self.q4x.is_none() && self.oss.is_none() && self.ds2.is_none() && self.lag.is_none() && self.glm.is_none() && self.bl3.is_none() && self.g4.is_none() && self.ds41.is_none() && self.nh.is_none() && self.nc.is_none() && self.layers.iter().all(|l| l.moe.is_none() && l.muse.is_none()) /* Muse Glimmer has a gate this pass does not compute */ && self.cfg.n_layer <= self.layers.len()
    }

    #[cfg(test)]
    fn plant(&self, mode: u8) -> bool {
        PLANT_MODE.load(std::sync::atomic::Ordering::Relaxed) == mode && PLANT_MODEL.load(std::sync::atomic::Ordering::Relaxed) == self as *const Model as usize
    }

    /// Adds the LoRA branches of each row's own set to `out` (`n` rows). With one set for all it is one call.
    fn lora_rows(&self, sets: &[Option<std::sync::Arc<LoraSet>>], layer: usize, kind: lora::Kind, xs: &[f32], out: &mut [f32]) {
        let n = sets.len();
        let key = |i: usize| sets[i].as_ref().map_or(0, |l| l.key);
        if lora::plant70(8) || (1..n).all(|i| key(i) == key(0)) {
            return self.lora_add(sets[0].as_deref(), layer, kind, xs, n, out);
        }
        let (din, dout) = (xs.len() / n, out.len() / n);
        for (i, set) in sets.iter().enumerate() {
            self.lora_add(set.as_deref(), layer, kind, &xs[i * din..(i + 1) * din], 1, &mut out[i * dout..(i + 1) * dout]);
        }
    }

    /// One token for each session: `tokens[i]` at position `pos[i]` of `ss[i]` (the position the session's next token takes).
    /// Writes the K/V of that position in every session and leaves the logits of the following token in `ss[i].logits`.
    /// The sessions are independent: different prompts, positions and lengths. They do not change `tokens` (the caller does).
    pub(crate) fn forward_multi(&self, ss: &mut [&mut Session], tokens: &[u32], pos: &[usize]) {
        let n = tokens.len();
        assert!(self.multi_supported(), "forward_multi: unsupported model");
        assert!(ss.len() == n && pos.len() == n);
        if n == 0 {
            return;
        }
        let c = &self.cfg;
        let (hd, n_head, n_kv, n_embd) = (c.head_dim, c.n_head, c.n_kv, c.n_embd);
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let group = n_head / n_kv;
        let mm = &self.gguf.mmap[..];
        assert!(tokens.iter().all(|&t| (t as usize) < c.n_vocab) && (0..n).all(|i| pos[i] < ss[i].ctx));
        let sets: Vec<_> = ss.iter().map(|s| self.lora_of(s)).collect();
        let ctx_max = ss.iter().map(|s| s.ctx).max().unwrap_or(0);

        let mut x = vec![0.0f32; n * n_embd];
        for (i, &tok) in tokens.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
        }
        if c.embed_scale != 1.0 {
            x.iter_mut().for_each(|v| *v *= c.embed_scale);
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * q_dim];
        let mut tmp = vec![0.0f32; n * n_embd];
        let mut gate = vec![0.0f32; n * c.n_ff];
        let mut up = vec![0.0f32; n * c.n_ff];
        let scale = if c.att_scale > 0.0 { c.att_scale } else { 1.0 / (hd as f32).sqrt() };
        let rs = c.residual_scale;
        let half = c.n_rot / 2;
        let m = c.rope_mscale;
        let has_local = self.layers.iter().any(|l| l.local);
        // the magnitude of the layers with local RoPE: the same as the global one in Gemma 3, 1 in the sliding layers of Aion (a74)
        let ml = if super::aion::plant(10) { m } else { self.local_mscale() };
        // sin/cos of every token at its OWN position (and its own session's context for the long-rope factors)
        let mut cs = vec![(0f32, 0f32); n * half];
        let mut cs_local = vec![(0f32, 0f32); if has_local { n * half } else { 0 }];
        let spark_cs = super::spark25::Tables::multi(&self.layers, pos); // Spark-X2.5 (a76): each kind of layer rotates another number of pairs; `None` for every other model
        for i in 0..n {
            #[allow(unused_mut)]
            let mut p = pos[i];
            #[cfg(test)]
            if self.plant(3) && n > 1 {
                p = pos[(i + 1) % n];
            }
            let inv_g = self.inv_global(ss[i].ctx);
            if let Some(mr) = &self.mrope {
                mrope_cs(&mut cs[i * half..(i + 1) * half], mrope_position(&ss[i].spans, p), inv_g, mr.sections, mr.interleaved, m);
                continue;
            }
            for j in 0..half {
                let (s1, c1) = rope_sin_cos(p as f32 * inv_g[j]);
                cs[i * half + j] = (s1 * m, c1 * m);
                if has_local {
                    let (s2, c2) = rope_sin_cos(p as f32 * self.inv_freq_local[j]);
                    cs_local[i * half + j] = (s2 * ml, c2 * ml);
                }
            }
        }

        for (li, l) in self.layers.iter().enumerate() {
            self.ls_begin(li); // layer streaming (P12)
            for i in 0..n {
                super::k2h::norm_multi(l.norm_groups, &mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            self.matmat(&l.wq, &xn, n, q_dim, &mut q);
            self.matmat(&l.wk, &xn, n, kv_dim, &mut kk);
            self.matmat(&l.wv, &xn, n, kv_dim, &mut vv);
            self.lora_rows(&sets, li, lora::Q, &xn, &mut q);
            self.lora_rows(&sets, li, lora::K, &xn, &mut kk);
            self.lora_rows(&sets, li, lora::V, &xn, &mut vv);
            for i in 0..n {
                let (qi, ki, vi) = (&mut q[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &mut vv[i * kv_dim..(i + 1) * kv_dim]);
                for (a, b) in qi.iter_mut().zip(&l.bq) {
                    *a += b;
                }
                for (a, b) in ki.iter_mut().zip(&l.bk) {
                    *a += b;
                }
                for (a, b) in vi.iter_mut().zip(&l.bv) {
                    *a += b;
                }
                let late = l.norm_after_rope && !super::hunyuan::plant(4);
                if !l.q_norm.is_empty() && !late {
                    qi.chunks_mut(l.q_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.q_norm, c.eps));
                }
                if !l.k_norm.is_empty() && !late {
                    ki.chunks_mut(l.k_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.k_norm, c.eps));
                }
                let table = if l.local { &cs_local } else { &cs };
                let cs_i = &table[i * half..(i + 1) * half];
                let cs_i = match (&spark_cs, &l.spark) {
                    (Some(t), Some(sp)) => t.row(sp, i),
                    _ => cs_i,
                };
                for h in 0..(if l.nope { 0 } else { n_head }) {
                    rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, c.rope_norm);
                }
                for h in 0..(if l.nope { 0 } else { n_kv }) {
                    rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, c.rope_norm);
                }
                if late {
                    super::norm_heads(qi, &l.q_norm, c.eps);
                    super::norm_heads(ki, &l.k_norm, c.eps);
                }
                super::mistral3::scale_q(qi, self.attn_temp, pos[i]);
                #[allow(unused_mut)]
                let mut dst = i;
                #[cfg(test)]
                if self.plant(4) && n > 1 {
                    dst = (i + 1) % n;
                }
                let (s, p) = (&mut *ss[dst], pos[i]);
                if s.q8 {
                    quantize_row(ki, &mut s.kq[li][p * kv_dim / kvq8::QB..(p + 1) * kv_dim / kvq8::QB]);
                    quantize_row(vi, &mut s.vq[li][p * kv_dim / kvq8::QB..(p + 1) * kv_dim / kvq8::QB]);
                } else if s.q4 {
                    super::kvq4::store(ki, vi, &mut s.k4[li], &mut s.v4[li], p, hd, s.rot);
                } else {
                    store_f16(ki, &mut s.k[li][p * kv_dim..(p + 1) * kv_dim]);
                    store_f16(vi, &mut s.v[li][p * kv_dim..(p + 1) * kv_dim]);
                }
            }
            {
                let views: Vec<KvView<'_>> = ss.iter().map(|s| s.kv_view(li)).collect();
                let t_att = std::time::Instant::now();
                att.par_chunks_mut(group * hd).enumerate().for_each_init(
                    || vec![0.0f32; group * ctx_max],
                    |sc, (idx, out)| {
                        let (i, g) = (idx / n_kv, idx % n_kv);
                        let qg = &q[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                        let p = pos[i];
                        let t0 = if l.swa { (p + 1).saturating_sub(c.window) } else { 0 };
                        #[allow(unused_mut)]
                        let mut view = &views[i];
                        #[cfg(test)]
                        if self.plant(1) && n > 1 {
                            view = &views[(i + 1) % n];
                        }
                        view.attend(qg, t0, p - t0, g, group, hd, kv_dim, scale, c.att_softcap, sc, out);
                    },
                );
                PH_NS[1].fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(sp) = &l.spark {
                super::spark25::gate_rows(self, sp, &xn, n, &mut q, &mut att); // Spark-X2.5 (a76): as in `forward` and `forward_batch`
            }
            self.matmat(&l.wo, &att, n, n_embd, &mut tmp);
            self.lora_rows(&sets, li, lora::O, &att, &mut tmp);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut tmp, &b.o); // a74 (Granite Code): as in `forward` and `forward_batch`
            }
            if !l.post_attn_norm.is_empty() {
                for t in tmp.chunks_mut(n_embd) {
                    rmsnorm_inplace(t, &l.post_attn_norm, c.eps);
                }
            }
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += rs * d;
            }

            for i in 0..n {
                super::k2h::norm_multi(l.norm_groups, &mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            self.matmat(&l.w_gate, &xn, n, c.n_ff, &mut gate);
            self.matmat(&l.w_up, &xn, n, c.n_ff, &mut up);
            self.lora_rows(&sets, li, lora::GATE, &xn, &mut gate);
            self.lora_rows(&sets, li, lora::UP, &xn, &mut up);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut gate, &b.gate);
                add_bias_rows(&mut up, &b.up);
            }
            if l.spark.is_some() {
                gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| super::spark25::gelu_erf_mul(gc, uc)); // Spark-X2.5 (a76): the exact GELU
            } else if c.gelu {
                gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| gelu_mul(gc, uc));
            } else {
                gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
            }
            self.matmat(&l.w_down, &gate, n, n_embd, &mut tmp);
            self.lora_rows(&sets, li, lora::DOWN, &gate, &mut tmp);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut tmp, &b.down);
            }
            if !l.post_ffn_norm.is_empty() {
                for t in tmp.chunks_mut(n_embd) {
                    rmsnorm_inplace(t, &l.post_ffn_norm, c.eps);
                }
            }
            for (a, d) in x.iter_mut().zip(&tmp) {
                *a += rs * d;
            }
        }

        // the logits of ALL rows in one pass over the vocabulary matrix (the biggest matrix of the model)
        for i in 0..n {
            super::k2h::norm_multi(self.out_groups(), &mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &self.out_norm, c.eps);
        }
        let nv = c.n_vocab;
        let mut lg = vec![0.0f32; n * nv];
        self.matmat(&self.output, &xn, n, nv, &mut lg);
        for i in 0..n {
            #[allow(unused_mut)]
            let mut dst = i;
            #[cfg(test)]
            if self.plant(2) && n > 1 {
                dst = (i + 1) % n;
            }
            let s = &mut *ss[dst];
            s.logits.copy_from_slice(&lg[i * nv..(i + 1) * nv]);
            self.scale_logits(&mut s.logits);
        }
    }
}
