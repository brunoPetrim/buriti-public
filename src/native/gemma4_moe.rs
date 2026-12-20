//! The mixture-of-experts block of Gemma 4 26B-A4B (A20 draft; `gemma4.cpp` of llama.cpp b12606 and `Gemma4TextRouter` / `Gemma4TextExperts` of
//! Transformers, read as text; NOTHING of it ran on a real file: the 14 GB file does not fit the development machine).
//!
//! Every layer of the 26B runs TWO feed-forward branches in parallel from the residual stream `x` (after the attention):
//! ```text
//! m1 = rmsnorm( dense_mlp( rmsnorm(x, ffn_norm) ), post_ffw_norm_1 )               dense GeGLU, width 2112
//! r  = rmsnorm_noweight(x) * (1/sqrt(n_embd)) * ffn_gate_inp.scale                  router input (a norm without weight, a fixed factor, a learned vector)
//! p  = softmax_f32( ffn_gate_inp.weight r )                                         over all 128 experts
//! top = the 8 largest p (a tie goes to the lower index); w = p[top] / sum(p[top]);  w *= ffn_down_exps.scale[expert]
//! m2 = rmsnorm( sum over top of w * down_e( gelu_tanh(gate_e h) * up_e h ), post_ffw_norm_2 ),   h = rmsnorm(x, pre_ffw_norm_2)
//! x += rmsnorm(m1 + m2, post_ffw_norm)                                              (the common post norm is in `gemma4.rs`)
//! ```
//! The expert weights are one tensor `ffn_gate_up_exps.weight [n_embd, 2*n_ff, n_expert]` (per expert the first `n_ff` rows are the gate, the next
//! `n_ff` the up projection) and `ffn_down_exps.weight [n_ff, n_embd, n_expert]`; a file that keeps `ffn_gate_exps` and `ffn_up_exps` apart is read too.
//! The loader slices each expert into three independent matrices (nothing is copied), so the engine's own kernels, repack and the bit-identity of the
//! one-token and the batch path apply unchanged: a batch groups the tokens by expert (one `matmat` per expert), a token runs `matvec`, and every
//! token adds its experts in index order. The per-expert scale is folded into the routing weight (HF does the same; llama.cpp multiplies the expert
//! output by it before the routing weight: the same number up to f32 rounding, which is NOT proven to be below the tolerance of the real-file comparison).

use super::*;

/// Hyperparameters of the expert block (the same for every layer).
pub(super) struct MoeCfg {
    n_expert: usize,
    n_used: usize,
    n_ff: usize,
}

/// The expert block of one layer.
pub(super) struct G4Moe {
    /// router: `n_expert` rows of `n_embd` f32 values
    gate_inp: Vec<f32>,
    /// learned vector multiplied into the router input (`ffn_gate_inp.scale`)
    inp_scale: Vec<f32>,
    /// per-expert factor of the routing weight (`ffn_down_exps.scale`)
    down_scale: Vec<f32>,
    experts: Vec<Expert>,
    pre_norm_2: Vec<f32>,
    post_norm_1: Vec<f32>,
    post_norm_2: Vec<f32>,
    n_expert: usize,
    n_used: usize,
    n_ff: usize,
}

impl G4Moe {
    /// Every matrix of the layer's experts (for the repack).
    pub(super) fn tensors_mut(&mut self) -> impl Iterator<Item = &mut Tensor> + '_ {
        self.experts.iter_mut().flat_map(|e| [&mut e.gate, &mut e.up, &mut e.down])
    }
}

/// Test switches (`BURITI_PLANT_A20_G4MOE=<n>`, test builds only; always false in the program). Each one must make a test of `gemma4_moe_tests.rs` fail:
/// 1 gate and up halves swapped; 2 weights not renormalised; 3 per-expert scale missed; 4 dense branch dropped; 5 router scale vector missed;
/// 6 router without 1/sqrt(n_embd); 7 router reads the expert-branch input; 8 post_ffw_norm_1 missed; 9 SiLU instead of GELU in the experts;
/// 10 the experts read ffn_norm instead of pre_ffw_norm_2; 11 a tie goes to the HIGHER index; 12 the scale is taken by pick position, not by expert;
/// 13 batch only: experts added in reverse order; 14 one expert too few; 15 post_ffw_norm_2 missed.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A20_G4MOE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// The expert hyperparameters of a file, or `None` for a dense Gemma 4 (no `expert_count`).
pub(super) fn read_cfg(g: &Gguf, key: &dyn Fn(&str) -> String) -> Result<Option<MoeCfg>, String> {
    let n_expert = match g.u64(&key("expert_count")) {
        Ok(x) if x > 0 => x as usize,
        _ => return Ok(None),
    };
    let n_used = g.u64(&key("expert_used_count"))? as usize;
    let n_ff = g.u64(&key("expert_feed_forward_length"))? as usize;
    if n_expert > 4096 || n_used == 0 || n_used > n_expert || n_ff == 0 || n_ff > 1 << 20 {
        return Err("inconsistent hyperparameters in the model (experts)".into());
    }
    Ok(Some(MoeCfg { n_expert, n_used, n_ff }))
}

/// Router, norms and experts of layer `i`.
pub(super) fn load_layer(g: &Gguf, i: usize, cfg: &MoeCfg, n_embd: usize) -> Result<G4Moe, String> {
    let p = |x: &str| format!("blk.{i}.{x}");
    let err = || format!("unexpected expert shapes in layer {i}");
    let (ne, nf) = (cfg.n_expert, cfg.n_ff);
    let v = |name: &str| load_vec(g, name);
    let gate_inp = v(&p("ffn_gate_inp.weight"))?;
    let inp_scale = v(&p("ffn_gate_inp.scale"))?;
    let down_scale = v(&p("ffn_down_exps.scale"))?;
    let (pre_norm_2, post_norm_1, post_norm_2) = (v(&p("pre_ffw_norm_2.weight"))?, v(&p("post_ffw_norm_1.weight"))?, v(&p("post_ffw_norm_2.weight"))?);
    if gate_inp.len() != ne * n_embd || inp_scale.len() != n_embd || down_scale.len() != ne || pre_norm_2.len() != n_embd || post_norm_1.len() != n_embd || post_norm_2.len() != n_embd {
        return Err(err());
    }
    let down = load_tensor(g, &p("ffn_down_exps.weight"))?;
    if down.cols != nf || down.rows != ne * n_embd {
        return Err(err());
    }
    let experts: Vec<Expert> = if g.tensors.contains_key(&p("ffn_gate_up_exps.weight")) {
        // fused: per expert `2 * nf` rows, the gate first and the up projection after it
        let gu = load_tensor(g, &p("ffn_gate_up_exps.weight"))?;
        if gu.cols != n_embd || gu.rows != ne * 2 * nf {
            return Err(err());
        }
        (0..ne).map(|e| Expert { gate: gu.slice_rows(e * 2 * nf, nf), up: gu.slice_rows(e * 2 * nf + nf, nf), down: down.slice_rows(e * n_embd, n_embd) }).collect()
    } else {
        let (gate, up) = (load_tensor(g, &p("ffn_gate_exps.weight"))?, load_tensor(g, &p("ffn_up_exps.weight"))?);
        if gate.cols != n_embd || gate.rows != ne * nf || up.cols != n_embd || up.rows != ne * nf {
            return Err(err());
        }
        (0..ne).map(|e| Expert { gate: gate.slice_rows(e * nf, nf), up: up.slice_rows(e * nf, nf), down: down.slice_rows(e * n_embd, n_embd) }).collect()
    };
    Ok(G4Moe { gate_inp, inp_scale, down_scale, experts, pre_norm_2, post_norm_1, post_norm_2, n_expert: ne, n_used: cfg.n_used, n_ff: nf })
}

/// The experts of one token from the router scores: softmax over all, the `k` largest (a tie goes to the LOWER index), renormalised to sum 1 when
/// `norm`, in index order (the order of the sum). The engine's `moe_select`; the wrapper only carries the planted tie bug.
pub(crate) fn select(logits: &[f32], k: usize, norm: bool) -> Vec<(usize, f32)> {
    // defect 2 lives here and not at the call: in the logits it is equivalent (post_ffw_norm_2 cancels a per-token scalar), so only the router test sees it
    let norm = norm && !plant(2);
    if plant(11) {
        let r: Vec<f32> = logits.iter().rev().copied().collect();
        let n = r.len();
        let mut v: Vec<(usize, f32)> = moe_select(&r, k, norm).into_iter().map(|(e, w)| (n - 1 - e, w)).collect();
        v.sort_by_key(|e| e.0);
        return v;
    }
    moe_select(logits, k, norm)
}

impl Model {
    /// The feed-forward of a Gemma 4 MoE layer. On entry `tmp` holds the output of the dense branch (`n` rows, BEFORE any norm) and `x` the residual
    /// stream after the attention; on exit `tmp` holds `post_ffw_norm_1(dense) + post_ffw_norm_2(experts)` (the caller applies `post_ffw_norm` and adds
    /// the residual). One code path for one token and for a batch (see the file header).
    pub(super) fn g4_moe_ffn(&self, m: &G4Moe, ffn_norm: &[f32], x: &[f32], tmp: &mut [f32], n: usize) {
        let d = self.cfg.n_embd;
        let eps = self.cfg.eps;
        let nf = m.n_ff;

        // the dense branch: its own post norm
        let mut row = vec![0.0f32; d];
        for i in 0..n {
            let t = &mut tmp[i * d..(i + 1) * d];
            if plant(4) {
                t.fill(0.0);
            } else if !plant(8) {
                row.copy_from_slice(t);
                rmsnorm(t, &row, &m.post_norm_1, eps);
            }
        }

        // the router: an unweighted norm of the residual, the fixed factor, the learned vector, the scores
        let root = 1.0 / (d as f32).sqrt();
        let mut picks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
        let mut h = vec![0.0f32; d];
        for i in 0..n {
            let xi = &x[i * d..(i + 1) * d];
            if plant(7) {
                rmsnorm(&mut h, xi, &m.pre_norm_2, eps);
            } else {
                h.copy_from_slice(xi);
            }
            rms_unweighted(&mut h, eps);
            for (j, v) in h.iter_mut().enumerate() {
                if !plant(6) {
                    *v *= root;
                }
                if !plant(5) {
                    *v *= m.inp_scale[j];
                }
            }
            let k = if plant(14) { m.n_used - 1 } else { m.n_used };
            let sel = select(&moe_logits(&m.gate_inp, &h), k, true);
            picks.push(
                sel.iter()
                    .enumerate()
                    .map(|(j, &(e, w))| {
                        let s = if plant(3) {
                            1.0
                        } else if plant(12) {
                            m.down_scale[j]
                        } else {
                            m.down_scale[e]
                        };
                        (e, w * s)
                    })
                    .collect(),
            );
        }

        // the input of the experts and the tokens of each expert
        let mut xn2 = vec![0.0f32; n * d];
        for i in 0..n {
            rmsnorm(&mut xn2[i * d..(i + 1) * d], &x[i * d..(i + 1) * d], if plant(10) { ffn_norm } else { &m.pre_norm_2[..] }, eps);
        }
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m.n_expert];
        for (i, sel) in picks.iter().enumerate() {
            for &(e, w) in sel {
                users[e].push((i, w));
            }
        }

        // experts in index order, so a token adds them in the same order whatever the batch (defect 13: reversed in a batch)
        let mut acc = vec![0.0f32; n * d];
        let order: Vec<usize> = if plant(13) && n > 1 { (0..m.n_expert).rev().collect() } else { (0..m.n_expert).collect() };
        self.moe_hint_users(&m.experts, &users);
        for e in order {
            let list = &users[e];
            if list.is_empty() {
                continue;
            }
            let mc = list.len();
            let ex = self.moe_expert(&m.experts[e]);
            let hin: Vec<f32> = list.iter().flat_map(|&(i, _)| xn2[i * d..(i + 1) * d].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; mc * nf], vec![0.0f32; mc * nf], vec![0.0f32; mc * d]);
            let (gt, ut) = if plant(1) { (&ex.up, &ex.gate) } else { (&ex.gate, &ex.up) };
            self.mm_g4(gt, &hin, mc, &mut gate);
            self.mm_g4(ut, &hin, mc, &mut up);
            for (g, u) in gate.chunks_mut(nf).zip(up.chunks(nf)) {
                if plant(9) {
                    silu_mul(g, u);
                } else {
                    gelu_mul(g, u);
                }
            }
            self.mm_g4(&ex.down, &gate, mc, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, dv) in acc[i * d..(i + 1) * d].iter_mut().zip(&down[j * d..(j + 1) * d]) {
                    *o += w * dv;
                }
            }
        }

        // the experts' own post norm, then the sum with the dense branch
        for i in 0..n {
            let a = &acc[i * d..(i + 1) * d];
            if plant(15) {
                row.copy_from_slice(a);
            } else {
                rmsnorm(&mut row, a, &m.post_norm_2, eps);
            }
            tmp[i * d..(i + 1) * d].iter_mut().zip(&row).for_each(|(t, r)| *t += r);
        }
    }
}
