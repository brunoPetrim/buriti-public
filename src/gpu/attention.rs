//! Attention for one token on the GPU (task G7): the f16 KV cache that stays in video memory, its append kernel and the
//! decode attention kernel with grouped-query attention and an optional sliding window.
//!
//! The cache layout is the CPU engine's (`Session::k/v`): one cache per layer, position `t` and KV head `g` start at
//! element `t * kv_dim + g * head_dim`, elements are f16, stored two per `u32` (no shader-f16 feature needed). The
//! attention kernel is deliberately simple (one workgroup per query head, scores in a global scratch row per head):
//! correctness first, the speed work is task G13.
//!
//! Round a77: with grouped-query attention the query heads of a group read the same K and V rows, so a second kernel
//! (`shaders/attn_decode_gqa.wgsl`, one workgroup per KV head) reads and unpacks every K and V word once for the whole group.
//! **It is OFF by default: measured, it is slower.** GeForce 940MX (Vulkan), `attention_timing`, one layer, two runs that agree,
//! microseconds per call, per-head kernel against the grouped one (loops over the heads written out):
//! - 14 heads, 2 KV heads, head_dim 64 (group 7): 124.3 against 310.9 at position 511, 593 against 1318 at position 2047; the per-head
//!   kernel takes 0.40 to 0.46 of the time of the grouped one at every position (0.15 to 0.20 of the form that keeps the loops);
//! - 32 heads, 8 KV heads, head_dim 64 (group 4): 241 against 262 at position 511, 851 against 1030 at position 2047 (0.82 to 0.92; 0.31
//!   to 0.44 of the form with loops).
//! The grouped kernel reads 7 times less of the cache and is still 2.2 to 2.5 times slower on the group of 7: one workgroup of 128 threads
//! per KV head does one after the other what the per-head kernel spreads over `group` times more workgroups. The answers were right (the
//! real-adapter tests of this file passed on that card). Another card may balance memory reads and threads differently, so the kernel stays
//! selectable: `BURITI_GPU_ATTN_GQA=1` (environment only, diagnosis, read once per process) asks for it when `n_head / n_kv >= 2`; it is then
//! checked against the per-head kernel on small data and the per-head kernel is the fallback. `BURITI_NO_GPU_ATTN_GQA=1` and
//! `BURITI_NO_GPU_FAST=1` (the plain kernels) keep the per-head kernel and win over the request. Without the request no grouped pipeline is
//! compiled and no check runs. The host writes the loops over the heads of the group out, one copy per head (`gqa_unroll`);
//! `BURITI_GPU_ATTN_GQA_LOOPS=1` (diagnosis) keeps them as loops when the grouped kernel is asked for.
//!
//! Per token a decoder calls, for each layer: `KvWrite::set_position` + a step of `kv_write`, then `Attention::
//! set_position` + a step of `attention`, all inside one `run_steps` submission.

use super::device::{GpuBuffer, GpuDevice, DEFAULT_TIMEOUT};
use super::kernels::grid_2d;
use super::ops::{make_call, Op, OpCall};

/// The attention shape of one layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape {
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    /// Capacity of the cache in positions (the context size the session was opened with).
    pub max_ctx: u32,
}

impl AttnShape {
    pub fn kv_dim(&self) -> u32 {
        self.n_kv * self.head_dim
    }
    pub fn group(&self) -> u32 {
        self.n_head / self.n_kv
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.n_head == 0 || self.n_kv == 0 || self.head_dim == 0 || self.max_ctx == 0 {
            return Err("attention: every dimension must be non-zero".into());
        }
        if self.n_head % self.n_kv != 0 {
            return Err(format!("attention: {} query heads are not a multiple of {} KV heads", self.n_head, self.n_kv));
        }
        if self.head_dim % 2 != 0 {
            return Err("attention: head_dim must be even (the cache stores f16 pairs)".into());
        }
        Ok(())
    }
    /// Bytes of one of the two caches (K or V) of a layer.
    pub fn cache_bytes(&self) -> u64 {
        self.max_ctx as u64 * self.kv_dim() as u64 * 2
    }
}

/// The K and V caches of one layer, zero-initialised.
pub struct KvCache {
    pub k: GpuBuffer,
    pub v: GpuBuffer,
    pub shape: AttnShape,
}

impl KvCache {
    pub fn new(dev: &GpuDevice, shape: AttnShape) -> Result<KvCache, String> {
        shape.validate()?;
        let bytes = shape.cache_bytes();
        Ok(KvCache { k: dev.create_storage(bytes, "kv.k")?, v: dev.create_storage(bytes, "kv.v")?, shape })
    }
}

impl Op {
    pub fn kv_write() -> Op {
        Op::from("op_kv_write", include_str!("shaders/kv_write.wgsl"))
    }
    pub fn attn_decode() -> Op {
        Op::from("op_attn_decode", include_str!("shaders/attn_decode.wgsl"))
    }
    /// The decode attention shared across a group of `group` query heads (`n_head / n_kv`): the group is a constant of the shader,
    /// written here the way the matvec kernels get their rows per workgroup. Run it with `Attention::new_grouped`.
    pub fn attn_decode_gqa(group: u32) -> Result<Op, String> {
        Self::attn_decode_gqa_form(group, !gqa_loops_kept())
    }
    /// `attn_decode_gqa` in one of its two forms: `unrolled` writes every loop over the heads of the group out (no loop counter and a
    /// constant index into the per-head values); otherwise the loops of the shader file stay. The arithmetic is the same.
    pub(crate) fn attn_decode_gqa_form(group: u32, unrolled: bool) -> Result<Op, String> {
        let wgsl = gqa_planted(gqa_source(group)?);
        let form = if unrolled { "u" } else { "l" };
        Ok(Op { key: format!("op_attn_decode_gqa{group}{form}{}", gqa_plant_tag()), wgsl: if unrolled { gqa_unroll(&wgsl, group) } else { wgsl } })
    }
    /// Test only: the grouped kernel with one text bug of `GQA_TEXT_BUGS` (put in before the loops are written out, as a plant is).
    #[cfg(test)]
    fn attn_decode_gqa_bug(group: u32, unrolled: bool, tag: &str) -> Op {
        let wgsl = gqa_text_bug(&gqa_source(group).unwrap(), tag);
        let form = if unrolled { "u" } else { "l" };
        Op { key: format!("op_attn_decode_gqa{group}{form}_{tag}"), wgsl: if unrolled { gqa_unroll(&wgsl, group) } else { wgsl } }
    }
}

/// The text of the grouped kernel with its group constant written in.
fn gqa_source(group: u32) -> Result<String, String> {
    if !(1..=GQA_MAX_GROUP).contains(&group) {
        return Err(format!("attention: the grouped kernel takes groups of 1 to {GQA_MAX_GROUP} query heads, not {group}"));
    }
    let src = include_str!("shaders/attn_decode_gqa.wgsl").replace("\r\n", "\n");
    if src.matches(GQA_GROUP_LINE).count() != 1 {
        return Err("internal error: the grouped attention shader has no group line".into());
    }
    // planted 5: the constant keeps its value of 1 while the host dispatches one workgroup per KV head
    Ok(if gqa_plant(5) { src } else { src.replace(GQA_GROUP_LINE, &gqa_group_line(group)) })
}

/// The loop variables of the loops over the heads of a group in the shader (`for (var i = 0u; i < GROUP; i = i + 1u) {`).
const GQA_LOOP_VARS: [&str; 2] = ["i", "iv"];

/// `line` with every whole word `var` replaced by `with` (a word is a run of letters, digits and underscores).
fn gqa_subst(line: &str, var: &str, with: &str) -> String {
    let mut out = String::with_capacity(line.len() + 8);
    let mut word = String::new();
    // the line break at the end is only there to flush the last word
    for ch in line.chars().chain(std::iter::once('\n')) {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            word.push(ch);
            continue;
        }
        if !word.is_empty() {
            out.push_str(if word == var { with } else { &word });
            word.clear();
        }
        if ch != '\n' {
            out.push(ch);
        }
    }
    out
}

/// Writes every loop over the heads of the group out: `group` copies of the body, each in its own block, with the loop variable replaced
/// by the number of the head. A loop is recognised by its exact first line and ends at the first line that is only the closing brace at
/// the same indentation; any other line is kept as it is (so a loop whose first line was changed by a planted bug stays a loop).
fn gqa_unroll(src: &str, group: u32) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = String::with_capacity(src.len() * 2);
    let mut at = 0;
    while at < lines.len() {
        let line = lines[at];
        let head = line.trim_start();
        let indent = &line[..line.len() - head.len()];
        let var = GQA_LOOP_VARS.iter().copied().find(|v| head == format!("for (var {v} = 0u; {v} < GROUP; {v} = {v} + 1u) {{"));
        let close = format!("{indent}}}");
        let end = lines[at + 1..].iter().position(|l| *l == close).map(|n| at + 1 + n);
        match (var, end) {
            (Some(v), Some(end)) => {
                for k in 0..group {
                    out.push_str(indent);
                    out.push_str("{\n");
                    for body in &lines[at + 1..end] {
                        out.push_str(&gqa_subst(body, v, &format!("{k}u")));
                        out.push('\n');
                    }
                    out.push_str(indent);
                    out.push_str("}\n");
                }
                at = end + 1;
            }
            _ => {
                out.push_str(line);
                out.push('\n');
                at += 1;
            }
        }
    }
    out
}

/// `BURITI_GPU_ATTN_GQA_LOOPS=1` (environment only, diagnosis, read once per process): the grouped kernel keeps its loops over the heads.
fn gqa_loops_kept() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var("BURITI_GPU_ATTN_GQA_LOOPS").map(|v| v == "1").unwrap_or(false))
}

/// The largest group of query heads the grouped kernel is built for: its shared memory is 1024 bytes per head of the group, and
/// 16 heads are the 16384 bytes every WebGPU device has.
pub const GQA_MAX_GROUP: u32 = 16;
const GQA_GROUP_LINE: &str = "const GROUP: u32 = 1u;";
/// Positions of the cache of the check of `Attention::auto` and its sliding window: the token at position 37 sees the positions 3 to 37,
/// so one run has a window start above zero and three rounds of 16 positions (both halves of the shared array and the reuse of the first).
const GQA_CHECK_CTX: u32 = 40;
const GQA_CHECK_WINDOW: u32 = 35;
/// The two kernels add in the same order, so they differ by far less; this is the tolerance of the attention tests.
const GQA_CHECK_TOL: f32 = 2e-5;

fn gqa_group_line(group: u32) -> String {
    format!("const GROUP: u32 = {group}u;")
}

/// Bytes of shared (workgroup) memory of the grouped kernel: `2 * 128 * GROUP` floats.
fn gqa_shared_bytes(group: u32) -> u32 {
    2 * 128 * 4 * group
}

/// Planted defects for the tests (`BURITI_PLANT_A77_GPU=<n>`), all in the grouped kernel: 1 a head of the group reads the query of the next
/// head, 2 the V sum of the last head of the group is dropped, 3 the window starts one position late, 4 the halves of a K word are swapped,
/// 5 the group constant is not written (it stays 1) while one workgroup per KV head is dispatched, 6 the check against the per-head kernel
/// accepts any difference, 7 the switches that keep the per-head kernel are ignored when the grouped kernel is asked for.
#[cfg(test)]
pub(crate) fn gqa_plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A77_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn gqa_plant(_n: u32) -> bool {
    false
}

/// The planted defects that are a change of the shader text: (tag, the marker, what replaces it). The first four are the plants 1 to 4.
#[cfg(test)]
const GQA_TEXT_BUGS: &[(&str, &str, &str)] = &[
    ("neighbour_query", "let qi = qb + i * hd + 2u * w;", "let qi = qb + ((i + 1u) % GROUP) * hd + 2u * w;"),
    ("last_head_v_dropped", "for (var iv = 0u; iv < GROUP; iv = iv + 1u) {", "for (var iv = 0u; iv + 1u < GROUP; iv = iv + 1u) {"),
    ("window_start_late", "let t0 = p[4];", "let t0 = p[4] + min(p[4], 1u);"),
    ("k_halves_swapped", "let kv = unpack2x16float(kc[wb + w]);", "let kv = unpack2x16float(kc[wb + w]).yx;"),
    ("no_scale", "sc[sb + i * stride + t] = tot * scale;", "sc[sb + i * stride + t] = tot;"),
    ("score_lane_dropped", "for (var l = 0u; l < 8u; l = l + 1u) {", "for (var l = 0u; l < 7u; l = l + 1u) {"),
    ("one_position_short", "let np = p[5];", "let np = p[5] - 1u;"),
    ("kv_head_is_query_head", "let kbw = (g * hd) >> 1u;", "let kbw = (h0 * hd) >> 1u;"),
    ("max_of_first_head", "m[i] = max(m[i], sc[sb + i * stride + t]);", "m[i] = max(m[i], sc[sb + t]);"),
    ("max_not_subtracted", "let e = exp(sc[sb + i * stride + t] - mx[i]);", "let e = exp(sc[sb + i * stride + t]);"),
    ("wrong_v_half", "o0[iv] = o0[iv] + e * v.x;", "o0[iv] = o0[iv] + e * v.y;"),
    ("v_head_offset", "vc[(t0 + j) * kvw + kbw + pr]", "vc[(t0 + j) * kvw + pr]"),
    ("group_partials_dropped", "for (var k = 1u; k < ng; k = k + 1u) {", "for (var k = 1u; k < 1u; k = k + 1u) {"),
    ("no_normalization", "out[ob] = a0 * inv[i];", "out[ob] = a0;"),
    ("inverse_of_first_head", "out[ob + 1u] = a1 * inv[i];", "out[ob + 1u] = a1 * inv[0];"),
    ("output_of_first_head", "let ob = qb + i * hd + 2u * pr;", "let ob = qb + 2u * pr;"),
];

/// The shader text with the text bug `tag` (test only; the marker must appear exactly once).
#[cfg(test)]
fn gqa_text_bug(src: &str, tag: &str) -> String {
    let &(_, from, to) = GQA_TEXT_BUGS.iter().find(|b| b.0 == tag).unwrap_or_else(|| panic!("no text bug '{tag}'"));
    assert_eq!(src.matches(from).count(), 1, "planted-bug marker '{from}' must appear exactly once");
    src.replace(from, to)
}

#[cfg(test)]
fn gqa_planted(src: String) -> String {
    for (on, tag) in [(gqa_plant(1), "neighbour_query"), (gqa_plant(2), "last_head_v_dropped"), (gqa_plant(3), "window_start_late"), (gqa_plant(4), "k_halves_swapped")] {
        if on {
            return gqa_text_bug(&src, tag);
        }
    }
    src
}
#[cfg(not(test))]
#[inline(always)]
fn gqa_planted(src: String) -> String {
    src
}

/// A planted shader gets its own pipeline-cache key.
#[cfg(test)]
fn gqa_plant_tag() -> String {
    (1..=5).find(|n| gqa_plant(*n)).map_or(String::new(), |n| format!("_plant{n}"))
}
#[cfg(not(test))]
#[inline(always)]
fn gqa_plant_tag() -> &'static str {
    ""
}

/// `BURITI_GPU_ATTN_GQA=1` in the environment (read once per process; diagnosis only, never settable from the web page): the grouped
/// kernel is asked for. It is off by default because it measured slower (the numbers are at the top of this file).
fn gqa_asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("BURITI_GPU_ATTN_GQA").map(|v| v == "1").unwrap_or(false))
}

/// `BURITI_NO_GPU_ATTN_GQA=1` or `BURITI_NO_GPU_FAST=1` in the environment (read once per process; never settable from the web page).
fn gqa_switched_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| ["BURITI_NO_GPU_ATTN_GQA", "BURITI_NO_GPU_FAST"].iter().any(|n| std::env::var(n).map(|v| v == "1").unwrap_or(false)))
}

/// Whether `Attention::auto` tries the grouped kernel: it was asked for (`asked`; it is off by default), no switch keeps the per-head
/// kernel (`switched_off` wins over the request), the group has at least two query heads and is one the kernel is built for, and its
/// shared memory is within the limit of the device.
fn gqa_wanted(group: u32, shared_limit: u32, asked: bool, switched_off: bool) -> bool {
    asked && (!switched_off || gqa_plant(7)) && (2..=GQA_MAX_GROUP).contains(&group) && gqa_shared_bytes(group) <= shared_limit
}

/// The KV append: buffers (`io`) kk (kv_dim f32), vv (kv_dim f32), cache.k, cache.v.
pub struct KvWrite {
    pub call: OpCall,
    shape: AttnShape,
}

impl KvWrite {
    pub fn new(dev: &GpuDevice, op: &Op, shape: AttnShape) -> Result<KvWrite, String> {
        shape.validate()?;
        let half = (shape.kv_dim() / 2) as u64;
        let groups = grid_2d(half.div_ceil(64), dev.caps.max_compute_workgroups_per_dimension)?;
        Ok(KvWrite { call: make_call(dev, op, &[shape.kv_dim(), 0], groups)?, shape })
    }
    /// Sets the position the next run writes (must be below `max_ctx`).
    pub fn set_position(&self, dev: &GpuDevice, pos: u32) -> Result<(), String> {
        if pos >= self.shape.max_ctx {
            return Err(format!("kv_write: position {pos} is outside the cache of {} positions", self.shape.max_ctx));
        }
        self.call.set_params(dev, &[self.shape.kv_dim(), pos])
    }
}

/// The attention of one token: buffers (`io`) q (n_head * head_dim f32), cache.k, cache.v, scores, out
/// (n_head * head_dim f32). `scores` comes from `Attention::scores_buffer`.
pub struct Attention {
    pub call: OpCall,
    pub shape: AttnShape,
    /// Scratch rows of `max_ctx` floats, one per query head.
    pub scores: GpuBuffer,
    /// The kernel of `call` (kept for `twin`) and whether it is the grouped one (one workgroup per KV head).
    op: Op,
    grouped: bool,
}

impl Attention {
    /// The per-head kernel (`Op::attn_decode`): one workgroup per query head.
    pub fn new(dev: &GpuDevice, op: &Op, shape: AttnShape) -> Result<Attention, String> {
        shape.validate()?;
        Self::build(dev, op, shape, shape.n_head, false)
    }
    /// The grouped kernel (`Op::attn_decode_gqa(shape.group())`): one workgroup per KV head. The buffers, the parameter words and
    /// `set_position` are the ones of `new`. An op built for another group is refused (its heads would not match the dispatch).
    pub fn new_grouped(dev: &GpuDevice, op: &Op, shape: AttnShape) -> Result<Attention, String> {
        shape.validate()?;
        let group = shape.group();
        if !(1..=GQA_MAX_GROUP).contains(&group) {
            return Err(format!("attention: the grouped kernel takes groups of 1 to {GQA_MAX_GROUP} query heads, not {group}"));
        }
        if gqa_shared_bytes(group) > dev.caps.max_compute_workgroup_storage_size {
            return Err(format!("attention: the grouped kernel needs {} bytes of shared memory, the device has {}", gqa_shared_bytes(group), dev.caps.max_compute_workgroup_storage_size));
        }
        if op.wgsl.matches(&gqa_group_line(group)).count() != 1 && !gqa_plant(5) {
            return Err(format!("attention: the grouped kernel was not built for groups of {group} query heads"));
        }
        Self::build(dev, op, shape, shape.n_kv, true)
    }
    fn build(dev: &GpuDevice, op: &Op, shape: AttnShape, workgroups: u32, grouped: bool) -> Result<Attention, String> {
        let groups = grid_2d(workgroups as u64, dev.caps.max_compute_workgroups_per_dimension)?;
        let scores = dev.create_storage(shape.n_head as u64 * shape.max_ctx as u64 * 4, "attn.scores")?;
        let scale = 1.0 / (shape.head_dim as f32).sqrt();
        let call = make_call(dev, op, &Self::words(&shape, 0, None, scale), groups)?;
        Ok(Attention { call, shape, scores, op: op.clone(), grouped })
    }
    /// The decode attention a model uses: the per-head kernel, unless the grouped kernel was asked for (`BURITI_GPU_ATTN_GQA=1`; it
    /// measured slower on the card it was timed on, see the top of this file). When asked for, it is used if no switch keeps the per-head
    /// kernel, the shape has groups of two or more query heads, the device has the shared memory for it and it agrees with the per-head
    /// kernel on small data (`gqa_selfcheck`). Anything that goes wrong with the grouped kernel means the per-head kernel: the choice can
    /// cost speed, never a wrong answer. Without the request nothing of the grouped kernel is built, compiled or run.
    ///
    /// In a TEST build on a software adapter this is always the per-head kernel (that adapter compiles and runs the grouped shader
    /// slowly, and every model test of the suite would pay for it if the variable were set); the grouped path is tested on that adapter
    /// by `a77_gqa_software_adapter`, through `auto_with`. A release build never takes this branch.
    pub fn auto(dev: &GpuDevice, shape: AttnShape) -> Result<Attention, String> {
        if cfg!(test) && dev.report.software {
            return Self::new(dev, &Op::attn_decode(), shape);
        }
        Self::auto_checked(dev, shape)
    }
    /// What `auto` does outside the test build: the request and the switches of the environment, then `auto_with`.
    fn auto_checked(dev: &GpuDevice, shape: AttnShape) -> Result<Attention, String> {
        Self::auto_with(dev, shape, gqa_asked(), gqa_switched_off())
    }
    /// The choice, the check and the fallback, with the request and the switches given by the caller (the tests pass them).
    fn auto_with(dev: &GpuDevice, shape: AttnShape, asked: bool, switched_off: bool) -> Result<Attention, String> {
        shape.validate()?;
        let plain = Op::attn_decode();
        if gqa_wanted(shape.group(), dev.caps.max_compute_workgroup_storage_size, asked, switched_off) {
            let tried = Op::attn_decode_gqa(shape.group()).and_then(|op| {
                gqa_selfcheck(dev, &plain, &op, shape)?;
                Self::new_grouped(dev, &op, shape)
            });
            match tried {
                Ok(a) => {
                    if std::env::var_os("BURITI_DIAG").is_some() {
                        eprintln!("[native] GPU decode attention: grouped kernel, {} query heads per KV head", shape.group());
                    }
                    return Ok(a);
                }
                // the engine says when it leaves a kernel out
                Err(e) => eprintln!("[native] GPU decode attention: the grouped kernel is not used ({e}); the per-head kernel stays"),
            }
        }
        Self::new(dev, &plain, shape)
    }
    /// A second attention with the kernel this one has (the sliding-window layers of a model keep their own position words), without
    /// another check.
    pub fn twin(&self, dev: &GpuDevice) -> Result<Attention, String> {
        if self.grouped {
            Self::new_grouped(dev, &self.op, self.shape)
        } else {
            Self::new(dev, &self.op, self.shape)
        }
    }
    /// True for the grouped kernel (one workgroup per KV head).
    #[allow(dead_code)]
    pub fn is_grouped(&self) -> bool {
        self.grouped
    }
    fn words(shape: &AttnShape, pos: u32, window: Option<u32>, scale: f32) -> [u32; 8] {
        let t0 = window.map_or(0, |w| (pos + 1).saturating_sub(w));
        [shape.n_head, shape.n_kv, shape.head_dim, shape.kv_dim(), t0, pos + 1 - t0, shape.max_ctx, scale.to_bits()]
    }
    /// The token at `pos` attends to positions `0..=pos`, or to the last `window` positions on a sliding-window layer
    /// (Gemma 3 local layers), exactly as the CPU engine does.
    pub fn set_position(&self, dev: &GpuDevice, pos: u32, window: Option<u32>) -> Result<(), String> {
        if pos >= self.shape.max_ctx {
            return Err(format!("attention: position {pos} is outside the cache of {} positions", self.shape.max_ctx));
        }
        if window == Some(0) {
            return Err("attention: a sliding window of 0 positions".into());
        }
        let scale = 1.0 / (self.shape.head_dim as f32).sqrt();
        self.call.set_params(dev, &Self::words(&self.shape, pos, window, scale))
    }
}

/// f16 values two per `u32`, as the caches hold them.
fn gqa_check_halves(count: usize, seed: u64, mul: f32) -> Vec<u8> {
    let h: Vec<u16> = super::pack::gen_x(count, seed).into_iter().map(|v| crate::native::f16::f32_to_f16(v * mul)).collect();
    h.chunks(2).flat_map(|p| (p[0] as u32 | (p.get(1).copied().unwrap_or(0) as u32) << 16).to_le_bytes()).collect()
}

/// The check that lets a model use the grouped kernel: `grouped` and the per-head kernel `plain` run on the same small random caches
/// and queries, with the heads of `shape`, over a sliding window that starts above position zero, and every output must agree within
/// `GQA_CHECK_TOL` (a value that is not a number counts as a difference). One dispatch and one small read-back per kernel, done once
/// when a model is opened.
fn gqa_selfcheck(dev: &GpuDevice, plain: &Op, grouped: &Op, shape: AttnShape) -> Result<(), String> {
    let sh = AttnShape { max_ctx: GQA_CHECK_CTX, ..shape };
    let n = (sh.n_head * sh.head_dim) as usize;
    let cells = (sh.max_ctx * sh.kv_dim()) as usize;
    let cache = KvCache::new(dev, sh)?;
    dev.upload_bytes(&cache.k, 0, &gqa_check_halves(cells, 0xA77, 2.0))?;
    dev.upload_bytes(&cache.v, 0, &gqa_check_halves(cells, 0xA78, 1.0))?;
    let q: Vec<f32> = super::pack::gen_x(n, 0xA79).into_iter().map(|v| v * 2.0).collect();
    let qb = dev.storage_from_f32(&q, "attn.check.q")?;
    let (a, b) = (Attention::new(dev, plain, sh)?, Attention::new_grouped(dev, grouped, sh)?);
    let (oa, ob) = (dev.create_storage(n as u64 * 4, "attn.check.a")?, dev.create_storage(n as u64 * 4, "attn.check.b")?);
    let pos = GQA_CHECK_CTX - 3;
    let mut worst = 0f32;
    a.set_position(dev, pos, Some(GQA_CHECK_WINDOW))?;
    b.set_position(dev, pos, Some(GQA_CHECK_WINDOW))?;
    a.call.run(dev, &[&qb, &cache.k, &cache.v, &a.scores, &oa], 1)?;
    b.call.run(dev, &[&qb, &cache.k, &cache.v, &b.scores, &ob], 1)?;
    let (x, y) = (dev.read_back_f32(&oa, n, DEFAULT_TIMEOUT)?, dev.read_back_f32(&ob, n, DEFAULT_TIMEOUT)?);
    for (u, v) in x.iter().zip(&y) {
        let d = (u - v).abs();
        worst = if d.is_nan() { f32::INFINITY } else { worst.max(d) };
    }
    gqa_check_verdict(worst)
}

/// The verdict of `gqa_selfcheck` for the largest difference it saw (infinite when a value was not a number).
fn gqa_check_verdict(worst: f32) -> Result<(), String> {
    if !(worst <= GQA_CHECK_TOL) && !gqa_plant(6) {
        return Err(format!("it differs from the per-head kernel by {worst:e} on the check data"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::device::DEFAULT_TIMEOUT;
    use crate::gpu::pack;
    use crate::gpu::select::AdapterSelector;
    use crate::native::f16::f32_to_f16;
    use crate::native::quant::f16_to_f32;
    use crate::native::vmath::attend_group;

    fn open_or_skip(sel: &AdapterSelector, what: &str) -> Option<crate::gpu::device::TestGpu> {
        match crate::gpu::device::open_serialized(sel) {
            Ok(d) => {
                println!("[{what}] adapter: {} ({}, {})", d.name(), d.report.backend, d.report.device_type);
                Some(d)
            }
            Err(e) => {
                println!("SKIP [{what}]: no GPU device could be created: {e}");
                None
            }
        }
    }

    fn replace_once(src: &str, from: &str, to: &str) -> String {
        assert_eq!(src.matches(from).count(), 1, "planted-bug marker '{from}' must appear exactly once");
        src.replace(from, to)
    }

    fn pack_halves(h: &[u16]) -> Vec<u8> {
        assert!(h.len() % 2 == 0);
        h.chunks(2).flat_map(|p| (p[0] as u32 | (p[1] as u32) << 16).to_le_bytes()).collect()
    }

    /// Exact (f64) attention for one query head over f16-decoded caches.
    fn exact_head(q: &[f32], kc: &[u16], vc: &[u16], sh: &AttnShape, h: usize, t0: usize, np: usize) -> Vec<f64> {
        let (hd, kv_dim) = (sh.head_dim as usize, sh.kv_dim() as usize);
        let g = h / sh.group() as usize;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut s: Vec<f64> = (0..np)
            .map(|t| (0..hd).map(|d| q[h * hd + d] as f64 * f16_to_f32(kc[(t0 + t) * kv_dim + g * hd + d]) as f64).sum::<f64>() * scale)
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for v in s.iter_mut() {
            *v = (*v - m).exp();
            sum += *v;
        }
        (0..hd).map(|d| (0..np).map(|t| s[t] * f16_to_f32(vc[(t0 + t) * kv_dim + g * hd + d]) as f64).sum::<f64>() / sum).collect()
    }

    struct Case {
        sh: AttnShape,
        pos: u32,
        window: Option<u32>,
        /// scale of the random query (large values give scores far above 88, where exp() without the max overflows)
        qs: f32,
    }

    /// Runs the attention kernel on random caches filled with f16 data (uploaded directly, so only the attention math is
    /// under test) and returns the worst error against the exact reference and the CPU engine's `attend_group`.
    fn run_case(dev: &GpuDevice, op: &Op, c: &Case, seed: u64) -> (f64, f64) {
        let att = Attention::new(dev, op, c.sh).unwrap();
        let (ex, cp, _) = run_case_att(dev, &att, c, seed);
        (ex, cp)
    }

    /// `run_case` for an attention that is already built (either kernel); also returns the output, to compare two kernels on the same data.
    fn run_case_att(dev: &GpuDevice, att: &Attention, c: &Case, seed: u64) -> (f64, f64, Vec<f32>) {
        let sh = c.sh;
        let (hd, kv_dim, max_ctx) = (sh.head_dim as usize, sh.kv_dim() as usize, sh.max_ctx as usize);
        let q: Vec<f32> = pack::gen_x(sh.n_head as usize * hd, seed).into_iter().map(|v| v * c.qs).collect();
        let kc: Vec<u16> = pack::gen_x(max_ctx * kv_dim, seed + 1).into_iter().map(|v| f32_to_f16(v * 2.0)).collect();
        let vc: Vec<u16> = pack::gen_x(max_ctx * kv_dim, seed + 2).into_iter().map(f32_to_f16).collect();
        let cache = KvCache::new(dev, sh).unwrap();
        dev.upload_bytes(&cache.k, 0, &pack_halves(&kc)).unwrap();
        dev.upload_bytes(&cache.v, 0, &pack_halves(&vc)).unwrap();
        att.set_position(dev, c.pos, c.window).unwrap();
        let qb = dev.storage_from_f32(&q, "t.q").unwrap();
        let ob = dev.create_storage((sh.n_head as usize * hd * 4) as u64, "t.out").unwrap();
        att.call.run(dev, &[&qb, &cache.k, &cache.v, &att.scores, &ob], 1).unwrap();
        let got = dev.read_back_f32(&ob, sh.n_head as usize * hd, DEFAULT_TIMEOUT).unwrap();

        let t0 = c.window.map_or(0, |w| (c.pos as usize + 1).saturating_sub(w as usize));
        let np = c.pos as usize + 1 - t0;
        let mut err_exact = 0f64;
        for h in 0..sh.n_head as usize {
            let want = exact_head(&q, &kc, &vc, &sh, h, t0, np);
            for d in 0..hd {
                let g = got[h * hd + d];
                err_exact = err_exact.max(if g.is_nan() { f64::INFINITY } else { (g as f64 - want[d]).abs() });
            }
        }
        // the CPU engine's own routine, group by group, as `Session` calls it
        let group = sh.group() as usize;
        let mut cpu = vec![0f32; sh.n_head as usize * hd];
        let mut scores = vec![0f32; group * (c.pos as usize + 1)];
        for g in 0..sh.n_kv as usize {
            let (a, b) = (g * group * hd, (g + 1) * group * hd);
            attend_group(&q[a..b], &kc[t0 * kv_dim..], &vc[t0 * kv_dim..], c.pos as usize - t0, g, group, hd, kv_dim, 1.0 / (hd as f32).sqrt(), &mut scores, &mut cpu[a..b]);
        }
        let err_cpu = got.iter().zip(&cpu).map(|(a, b)| if a.is_nan() { f64::INFINITY } else { (*a as f64 - *b as f64).abs() }).fold(0.0, f64::max);
        (err_exact, err_cpu, got)
    }

    // Shapes: Qwen 2.5 0.5B (GQA 7:1), plain MHA with a head_dim of 128, a head_dim above the 128-thread workgroup (Gemma-like 256),
    // and a head_dim that is not a power of two. Positions cover one position, short, more positions than threads, and a window.
    fn cases() -> Vec<Case> {
        let qwen = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 400 };
        let mha = AttnShape { n_head: 8, n_kv: 8, head_dim: 128, max_ctx: 200 };
        let wide = AttnShape { n_head: 4, n_kv: 1, head_dim: 256, max_ctx: 150 };
        let odd = AttnShape { n_head: 6, n_kv: 3, head_dim: 96, max_ctx: 150 };
        vec![
            Case { sh: qwen, pos: 0, window: None, qs: 2.0 },
            Case { sh: qwen, pos: 6, window: None, qs: 2.0 },
            Case { sh: qwen, pos: 130, window: None, qs: 2.0 },
            Case { sh: qwen, pos: 399, window: None, qs: 2.0 },
            Case { sh: qwen, pos: 300, window: Some(64), qs: 2.0 },
            Case { sh: mha, pos: 77, window: None, qs: 2.0 },
            Case { sh: wide, pos: 140, window: None, qs: 2.0 },
            Case { sh: odd, pos: 129, window: Some(100), qs: 2.0 },
            // huge scores: the softmax must subtract the maximum
            Case { sh: qwen, pos: 200, window: None, qs: 2000.0 },
        ]
    }

    // f16 caches are read exactly on both sides, so the error is float summation order and exp(): the measured worst case
    // is far below this; a wrong kernel is orders of magnitude above.
    const TOL: f64 = 2e-5;

    fn check_all(dev: &GpuDevice, op: &Op) -> (f64, f64) {
        let (mut ex, mut cp) = (0f64, 0f64);
        for (i, c) in cases().iter().enumerate() {
            let (e1, e2) = run_case(dev, op, c, 100 + i as u64 * 10);
            println!("  case {i}: heads {}/{} hd {} pos {} window {:?}: exact {e1:.3e}, cpu {e2:.3e}", c.sh.n_head, c.sh.n_kv, c.sh.head_dim, c.pos, c.window);
            ex = ex.max(e1);
            cp = cp.max(e2);
        }
        (ex, cp)
    }

    fn selector() -> AdapterSelector {
        std::env::var("BURITI_TEST_ADAPTER").map(|s| AdapterSelector::parse(&s)).unwrap_or(AdapterSelector::Best)
    }

    #[test]
    fn shape_validation_is_pure() {
        assert!(AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 8 }.validate().is_ok());
        assert!(AttnShape { n_head: 14, n_kv: 4, head_dim: 64, max_ctx: 8 }.validate().is_err());
        assert!(AttnShape { n_head: 14, n_kv: 2, head_dim: 63, max_ctx: 8 }.validate().is_err());
        assert!(AttnShape { n_head: 0, n_kv: 2, head_dim: 64, max_ctx: 8 }.validate().is_err());
        assert_eq!(AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 4096 }.cache_bytes(), 4096 * 128 * 2);
        // words(): the window start and the number of positions, as `model.rs` computes t0 and `pos - t0`
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 400 };
        let w = Attention::words(&sh, 300, Some(64), 0.125);
        assert_eq!((w[4], w[5]), (237, 64));
        let w = Attention::words(&sh, 10, Some(64), 0.125);
        assert_eq!((w[4], w[5]), (0, 11));
        let w = Attention::words(&sh, 10, None, 0.125);
        assert_eq!((w[4], w[5]), (0, 11));
    }

    #[test]
    fn software_adapter_attention() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        let (ex, cp) = check_all(&dev, &Op::attn_decode());
        assert!(ex < TOL && cp < TOL, "attention error vs exact {ex:e}, vs CPU engine {cp:e}");
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_attention() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        let (ex, cp) = check_all(&dev, &Op::attn_decode());
        assert!(ex < TOL && cp < TOL, "attention error vs exact {ex:e}, vs CPU engine {cp:e}");
    }

    /// Planted bugs: each broken kernel must exceed the tolerance on at least one case.
    fn planted_bugs_fail(dev: &GpuDevice) {
        let base = Op::attn_decode();
        let src = base.wgsl.clone();
        let bugs: Vec<(&str, String)> = vec![
            ("gqa_modulo", replace_once(&src, "let g = h / group;", "let g = h % n_kv;")),
            ("no_scale", replace_once(&src, "sc[sb + t] = tot * scale;", "sc[sb + t] = tot;")),
            ("window_ignored", replace_once(&src, "let t0 = p[4];", "let t0 = 0u;")),
            ("one_position_short", replace_once(&src, "let np = p[5];", "let np = p[5] - 1u;")),
            ("no_normalization", replace_once(&src, "out[qb + 2u * pr] = o0 * inv;", "out[qb + 2u * pr] = o0;")),
            ("no_normalization_odd_half", replace_once(&src, "out[qb + 2u * pr + 1u] = o1 * inv;", "out[qb + 2u * pr + 1u] = o1;")),
            ("wrong_k_half", replace_once(&src, "s = s + q[qb + 2u * w] * kv.x + q[qb + 2u * w + 1u] * kv.y;", "s = s + q[qb + 2u * w] * kv.y + q[qb + 2u * w + 1u] * kv.x;")),
            ("wrong_v_half", replace_once(&src, "o0 = o0 + e * v.x;", "o0 = o0 + e * v.y;")),
            ("score_lane_dropped", replace_once(&src, "for (var l = 0u; l < 8u; l = l + 1u) {", "for (var l = 0u; l < 7u; l = l + 1u) {")),
            ("position_groups_skip", replace_once(&src, "for (var j = jg; j < np; j = j + ng) {", "for (var j = jg; j < (np + 1u) / 2u; j = j + ng) {")),
            ("group_partials_dropped", replace_once(&src, "for (var k = 1u; k < ng; k = k + 1u) {", "for (var k = 1u; k < 1u; k = k + 1u) {")),
            ("v_head_offset", replace_once(&src, "vc[(t0 + j) * kvw + kbw + pr]", "vc[(t0 + j) * kvw + pr]")),
            ("max_not_subtracted", replace_once(&src, "let e = exp(sc[sb + t] - mx);", "let e = exp(sc[sb + t]);")),
        ];
        for (tag, wgsl) in bugs {
            let op = base.with_wgsl(tag, wgsl);
            let (ex, cp) = check_all(dev, &op);
            assert!(ex >= TOL || cp >= TOL, "planted bug '{tag}' was not detected (errors {ex:e} / {cp:e})");
            println!("planted bug '{tag}' detected (errors {ex:.2e} / {cp:.2e})");
        }
    }

    #[test]
    fn software_adapter_planted_bugs() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        planted_bugs_fail(&dev);
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_planted_bugs() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        planted_bugs_fail(&dev);
    }

    /// The KV append: the packed halves must be BIT-IDENTICAL to the CPU conversion (`f32_to_f16`: round to nearest even, saturating, NaN as
    /// 0x7E00), including values above 65504, infinities, NaN, subnormal halves and exact halves.
    fn kv_write_matches(dev: &GpuDevice, op: &Op) -> (usize, usize, usize) {
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 40 };
        let kv_dim = sh.kv_dim() as usize;
        let cache = KvCache::new(dev, sh).unwrap();
        let w = KvWrite::new(dev, op, sh).unwrap();
        let (mut total, mut differ, mut far) = (0usize, 0usize, 0usize);
        for pos in [0u32, 1, 7, 39] {
            // include a value above 65504, values below the f16 normal range and exact halves
            let mut kk: Vec<f32> = pack::gen_x(kv_dim, 500 + pos as u64).into_iter().map(|v| v * 3.0).collect();
            kk[3] = 1.0e-6;
            kk[4] = 0.5;
            kk[5] = -0.25;
            kk[6] = 1.0e6;
            kk[7] = -1.0e6;
            kk[8] = f32::INFINITY;
            kk[9] = f32::NEG_INFINITY;
            kk[10] = f32::NAN;
            kk[11] = 3.0e-8;
            kk[12] = 6.0e-8;
            kk[13] = 65519.0;
            kk[14] = 65520.0;
            kk[15] = 2049.0;
            kk[16] = 2051.0;
            kk[17] = -0.0;
            let vv: Vec<f32> = pack::gen_x(kv_dim, 600 + pos as u64).into_iter().map(|v| v * 0.01).collect();
            let kb = dev.storage_from_f32(&kk, "t.kk").unwrap();
            let vb = dev.storage_from_f32(&vv, "t.vv").unwrap();
            w.set_position(dev, pos).unwrap();
            w.call.run(dev, &[&kb, &vb, &cache.k, &cache.v], 1).unwrap();
            let bytes = dev.read_back(&cache.k, 0, sh.cache_bytes(), DEFAULT_TIMEOUT).unwrap();
            let vbytes = dev.read_back(&cache.v, 0, sh.cache_bytes(), DEFAULT_TIMEOUT).unwrap();
            for (src, raw) in [(&kk, &bytes), (&vv, &vbytes)] {
                for i in 0..kv_dim {
                    let off = (pos as usize * kv_dim + i) * 2;
                    let got = u16::from_le_bytes([raw[off], raw[off + 1]]);
                    let want = f32_to_f16(src[i]);
                    total += 1;
                    if got != want {
                        differ += 1;
                        if (got as i32 - want as i32).abs() > 1 {
                            far += 1;
                        }
                    }
                }
            }
        }
        // positions that were never written stay zero
        let bytes = dev.read_back(&cache.k, 0, sh.cache_bytes(), DEFAULT_TIMEOUT).unwrap();
        assert!(bytes[(2 * kv_dim) * 2..(3 * kv_dim) * 2].iter().all(|&b| b == 0), "an unwritten position must stay zero");
        (total, differ, far)
    }

    fn kv_write_check(dev: &GpuDevice) {
        let (total, differ, far) = kv_write_matches(dev, &Op::kv_write());
        println!("kv_write: {total} halves, {differ} differ from the CPU conversion");
        assert_eq!((differ, far), (0, 0), "the GPU conversion must be bit-identical to the CPU one");
        // planted bugs
        let base = Op::kv_write();
        let src = base.wgsl.clone();
        for (tag, wgsl) in [
            ("wrong_position", replace_once(&src, "let dst = p[1] * half_dim + i;", "let dst = p[1] * half_dim + i + 1u;")),
            ("halves_swapped", replace_once(&src, "kc[dst] = f32_to_f16(kk[2u * i]) | (f32_to_f16(kk[2u * i + 1u]) << 16u);", "kc[dst] = f32_to_f16(kk[2u * i + 1u]) | (f32_to_f16(kk[2u * i]) << 16u);")),
            ("v_not_written", replace_once(&src, "vc[dst] = f32_to_f16(vv[2u * i]) | (f32_to_f16(vv[2u * i + 1u]) << 16u);", "")),
            ("truncates_instead_of_rounding", replace_once(&src, "if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) == 1u)) { h = h + 1u; }", "")),
            ("ties_always_round_up", replace_once(&src, "if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) == 1u)) { h = h + 1u; }", "if (rem >= 0x1000u) { h = h + 1u; }")),
            ("subnormals_flushed", replace_once(&src, "if (e < -10) { return sign; }", "if (e < 1) { return sign; }")),
            ("nan_as_infinity", replace_once(&src, "return sign_in | 0x7E00u;", "return sign_in | 0x7BFFu;")),
        ] {
            let (t, d, f) = kv_write_matches_catching(dev, &base.with_wgsl(tag, wgsl));
            assert!(d > 0 || f > 0, "planted bug '{tag}' was not detected (of {t} halves)");
            println!("planted kv_write bug '{tag}' detected ({d} of {t} halves differ)");
        }
    }

    fn kv_write_matches_catching(dev: &GpuDevice, op: &Op) -> (usize, usize, usize) {
        // a planted bug may also break the "unwritten stays zero" check: treat that panic as detection
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kv_write_matches(dev, op))) {
            Ok(r) => r,
            Err(_) => (1, 1, 1),
        }
    }

    #[test]
    fn software_adapter_kv_write() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        kv_write_check(&dev);
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_kv_write() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        kv_write_check(&dev);
    }

    /// End to end: kv_write token by token, then the attention, against the exact reference computed from the f16 values the CPU
    /// conversion produces (the GPU cache is bit-identical to them).
    fn decode_loop(dev: &GpuDevice) -> f64 {
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 64 };
        let att = Attention::new(dev, &Op::attn_decode(), sh).unwrap();
        decode_loop_with(dev, &att, 40, None)
    }

    /// The loop of `decode_loop` for any attention (either kernel), over `count` positions, with an optional sliding window.
    fn decode_loop_with(dev: &GpuDevice, att: &Attention, count: usize, window: Option<u32>) -> f64 {
        let sh = att.shape;
        let (hd, kv_dim, ctx) = (sh.head_dim as usize, sh.kv_dim() as usize, sh.max_ctx as usize);
        assert!(count <= ctx);
        let cache = KvCache::new(dev, sh).unwrap();
        let wop = Op::kv_write();
        let kw = KvWrite::new(dev, &wop, sh).unwrap();
        let (mut kc, mut vc) = (vec![0u16; ctx * kv_dim], vec![0u16; ctx * kv_dim]);
        let mut worst = 0f64;
        for pos in 0..count {
            let kk = pack::gen_x(kv_dim, 900 + pos as u64);
            let vv = pack::gen_x(kv_dim, 1900 + pos as u64);
            for i in 0..kv_dim {
                kc[pos * kv_dim + i] = f32_to_f16(kk[i]);
                vc[pos * kv_dim + i] = f32_to_f16(vv[i]);
            }
            let q: Vec<f32> = pack::gen_x(sh.n_head as usize * hd, 2900 + pos as u64);
            let (kb, vb, qb) = (dev.storage_from_f32(&kk, "t.kk").unwrap(), dev.storage_from_f32(&vv, "t.vv").unwrap(), dev.storage_from_f32(&q, "t.q").unwrap());
            let ob = dev.create_storage((sh.n_head as usize * hd * 4) as u64, "t.out").unwrap();
            kw.set_position(dev, pos as u32).unwrap();
            att.set_position(dev, pos as u32, window).unwrap();
            let t0 = window.map_or(0, |w| (pos + 1).saturating_sub(w as usize));
            // one submission: append, then attend (the order of steps is the order of execution)
            dev.run_steps(&[kw.call.step(&[&kb, &vb, &cache.k, &cache.v]), att.call.step(&[&qb, &cache.k, &cache.v, &att.scores, &ob])], 1, DEFAULT_TIMEOUT).unwrap();
            let got = dev.read_back_f32(&ob, sh.n_head as usize * hd, DEFAULT_TIMEOUT).unwrap();
            for h in 0..sh.n_head as usize {
                let want = exact_head(&q, &kc, &vc, &sh, h, t0, pos + 1 - t0);
                for d in 0..hd {
                    let g = got[h * hd + d];
                    worst = worst.max(if g.is_nan() { f64::INFINITY } else { (g as f64 - want[d]).abs() });
                }
            }
        }
        worst
    }

    /// Informative timing (not a pass/fail gate): the decode attention of one layer at several positions, BOTH kernels in the same process
    /// (the per-head kernel and the grouped one of round a77, the latter in its two forms: loops over the heads written out, which is what
    /// a model uses, and kept as loops), alternated run by run. The default shape is a Qwen 2.5 0.5B layer (14 heads,
    /// 2 KV heads, head_dim 64); `BURITI_TEST_ATTN_SHAPE=<n_head>,<n_kv>,<head_dim>` times another (32,8,64 is Llama 3.2 1B, 4,1,256 Gemma 3 1B).
    /// `BURITI_TEST_ATTN_KERNEL=old` or `gqa` times one kernel only. Median of 3 runs of 20 calls inside one pass; GPU time from timestamp
    /// queries when the adapter has them, wall clock otherwise (the wall clock includes the submission overhead, about 0.13 to 0.2 ms per call
    /// on the 940MX, see D65).
    #[test]
    #[ignore = "informative timing on a real GPU: BURITI_TEST_ADAPTER=<selector> (default: best)"]
    fn attention_timing() {
        let Some(dev) = open_or_skip(&selector(), "timing") else { return };
        let dims: Vec<u32> = std::env::var("BURITI_TEST_ATTN_SHAPE").unwrap_or_else(|_| "14,2,64".into()).split(',').map(|v| v.trim().parse().expect("BURITI_TEST_ATTN_SHAPE=<n_head>,<n_kv>,<head_dim>")).collect();
        assert_eq!(dims.len(), 3, "BURITI_TEST_ATTN_SHAPE=<n_head>,<n_kv>,<head_dim>");
        let sh = AttnShape { n_head: dims[0], n_kv: dims[1], head_dim: dims[2], max_ctx: 4096 };
        sh.validate().unwrap();
        let which = std::env::var("BURITI_TEST_ATTN_KERNEL").unwrap_or_else(|_| "both".into());
        let (kv_dim, n) = (sh.kv_dim() as usize, (sh.n_head * sh.head_dim) as usize);
        let cache = KvCache::new(&dev, sh).unwrap();
        let h: Vec<u16> = pack::gen_x(sh.max_ctx as usize * kv_dim, 7).into_iter().map(f32_to_f16).collect();
        dev.upload_bytes(&cache.k, 0, &pack_halves(&h)).unwrap();
        dev.upload_bytes(&cache.v, 0, &pack_halves(&h)).unwrap();
        let mut kernels: Vec<(&str, Attention)> = Vec::new();
        if which != "gqa" {
            kernels.push(("per head", Attention::new(&dev, &Op::attn_decode(), sh).unwrap()));
        }
        if which != "old" {
            kernels.push(("grouped", Attention::new_grouped(&dev, &Op::attn_decode_gqa_form(sh.group(), true).unwrap(), sh).unwrap()));
            kernels.push(("g. loops", Attention::new_grouped(&dev, &Op::attn_decode_gqa_form(sh.group(), false).unwrap(), sh).unwrap()));
        }
        let q = dev.storage_from_f32(&pack::gen_x(n, 8), "t.q").unwrap();
        let out = dev.create_storage(n as u64 * 4, "t.out").unwrap();
        println!("attention timing on {} ({} heads, {} KV heads, head_dim {}, {} f16 KV, one layer, per call):", dev.name(), sh.n_head, sh.n_kv, sh.head_dim, kv_dim);
        // compile and warm both before any number is taken
        for (_, att) in &kernels {
            att.set_position(&dev, 63, None).unwrap();
            att.call.run(&dev, &[&q, &cache.k, &cache.v, &att.scores, &out], 2).unwrap();
        }
        for pos in [0u32, 127, 511, 2047, 4095] {
            let mut us: Vec<Vec<f64>> = vec![Vec::new(); kernels.len()];
            for _ in 0..3 {
                for (i, (_, att)) in kernels.iter().enumerate() {
                    att.set_position(&dev, pos, None).unwrap();
                    let t = att.call.run(&dev, &[&q, &cache.k, &cache.v, &att.scores, &out], 20).unwrap();
                    us[i].push(t.gpu_seconds.unwrap_or(t.wall_seconds) / 20.0 * 1e6);
                }
            }
            for v in us.iter_mut() {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            }
            for (i, (name, att)) in kernels.iter().enumerate() {
                // bytes of K and V the kernel reads per call: the per-head kernel reads the rows of a KV head once per query head of its group
                let rows = (if att.is_grouped() { sh.n_kv } else { sh.n_head }) as f64;
                let bytes = rows * (pos as f64 + 1.0) * sh.head_dim as f64 * 2.0 * 2.0;
                println!("  pos {pos:>5} {name:<8}: {:>8.1} us (min {:.1}, max {:.1}); reads {:.2} MB of KV, {:.1} GB/s effective", us[i][1], us[i][0], us[i][2], bytes / 1e6, bytes / (us[i][1] * 1e-6) / 1e9);
            }
            if kernels.len() == 3 {
                println!("  pos {pos:>5} per head / grouped: {:.2}x; per head / grouped with loops: {:.2}x", us[0][1] / us[1][1], us[0][1] / us[2][1]);
            }
        }
    }

    #[test]
    fn software_adapter_decode_loop() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        let worst = decode_loop(&dev);
        println!("decode loop worst error {worst:.3e}");
        assert!(worst < 1e-3, "decode loop error {worst:e}");
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn real_adapter_decode_loop() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        let worst = decode_loop(&dev);
        println!("decode loop worst error {worst:.3e}");
        assert!(worst < 1e-3, "decode loop error {worst:e}");
    }

    // ---------------------------------------------------------------- a77: the kernel shared across a grouped-query group

    /// Parses, validates and translates a shader with the compiler inside wgpu, for the backends this platform is built with (as `gpu::fast` does).
    fn naga_validate(src: &str, what: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{what}: {}\n{src}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src)));
        #[cfg(any(windows, target_os = "linux"))]
        {
            let o = naga::back::spv::Options { lang_version: (1, 3), ..Default::default() };
            let words = naga::back::spv::write_vec(&module, &info, &o, None).unwrap_or_else(|e| panic!("{what}: SPIR-V: {e}"));
            assert!(words.len() > 100, "{what}: empty SPIR-V");
        }
        #[cfg(windows)]
        {
            let o = naga::back::hlsl::Options { shader_model: naga::back::hlsl::ShaderModel::V6_2, ..Default::default() };
            let po = naga::back::hlsl::PipelineOptions::default();
            let mut text = String::new();
            naga::back::hlsl::Writer::new(&mut text, &o, &po).write(&module, &info, None).unwrap_or_else(|e| panic!("{what}: HLSL: {e}"));
            assert!(text.contains("numthreads"), "{what}: HLSL without an entry point");
        }
        #[cfg(target_os = "macos")]
        {
            let o = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            let (text, _) = naga::back::msl::write_string(&module, &info, &o, &Default::default()).unwrap_or_else(|e| panic!("{what}: MSL: {e}"));
            assert!(text.contains("kernel void"), "{what}: MSL without an entry point");
        }
    }

    /// No GPU: the grouped kernel is a valid shader for every group it is built for (and so is the per-head one), and every text bug of the
    /// table still finds its marker exactly once.
    #[test]
    fn a77_gqa_kernel_is_a_valid_shader_for_every_group() {
        naga_validate(&Op::attn_decode().wgsl, "attn_decode");
        for group in 1..=GQA_MAX_GROUP {
            for unrolled in [false, true] {
                naga_validate(&Op::attn_decode_gqa_form(group, unrolled).unwrap().wgsl, &format!("attn_decode_gqa, group {group}, unrolled {unrolled}"));
            }
        }
        for (tag, _, _) in GQA_TEXT_BUGS {
            for unrolled in [false, true] {
                naga_validate(&Op::attn_decode_gqa_bug(7, unrolled, tag).wgsl, &format!("attn_decode_gqa with the text bug {tag}, unrolled {unrolled}"));
            }
        }
        assert!(Op::attn_decode_gqa(0).is_err() && Op::attn_decode_gqa(GQA_MAX_GROUP + 1).is_err());
    }

    /// No GPU: the loops over the heads written out. Every K word and every V word is still read and unpacked in ONE place, for all the
    /// heads of the group.
    #[test]
    fn a77_gqa_unrolled_form_has_one_copy_per_head() {
        assert_eq!(gqa_subst("let qi = qb + i * hd + lid.x; if (side == i) { s[i] = inv[i]; }", "i", "5u"), "let qi = qb + 5u * hd + lid.x; if (side == 5u) { s[5u] = inv[5u]; }");
        assert_eq!(gqa_subst("o0[iv] = o0[iv] + e * v.x;", "iv", "2u"), "o0[2u] = o0[2u] + e * v.x;");
        assert_eq!(gqa_subst("o0[iv] = i;", "i", "2u"), "o0[iv] = 2u;");
        for group in [1u32, 3, 7, 16] {
            let (l, u) = (Op::attn_decode_gqa_form(group, false).unwrap(), Op::attn_decode_gqa_form(group, true).unwrap());
            assert_ne!(l.key, u.key);
            assert!(l.wgsl.contains("i < GROUP;") && !u.wgsl.contains("< GROUP;"), "group {group}: a loop over the heads is left");
            assert_eq!(u.wgsl.matches(&gqa_group_line(group)).count(), 1);
            let last = group - 1;
            assert!(u.wgsl.contains(&format!("s[{last}u] = s[{last}u] + q[qi] * kv.x + q[qi + 1u] * kv.y;")), "group {group}: the score of the last head");
            assert!(u.wgsl.contains(&format!("o1[{last}u] = o1[{last}u] + e * v.y;")) && !u.wgsl.contains(&format!("[{group}u]")), "group {group}: the heads of the V sum");
            for text in [&l.wgsl, &u.wgsl] {
                assert_eq!(text.matches("unpack2x16float(kc[").count(), 1, "group {group}: a K word is unpacked once for the whole group");
                assert_eq!(text.matches("unpack2x16float(vc[").count(), 1, "group {group}: a V word is unpacked once for the whole group");
                assert_eq!(text.matches("workgroupBarrier();").count(), l.wgsl.matches("workgroupBarrier();").count(), "group {group}: the barriers do not grow with the group");
            }
            assert_eq!(u.wgsl.matches("let qi = ").count(), group as usize);
        }
    }

    /// No GPU: the group constant is written into the shader, the rule of `Attention::auto` and the verdict of its check. Catches the
    /// plants 5, 6 and 7.
    #[test]
    fn a77_gqa_group_constant_and_selection() {
        for group in [2u32, 3, 4, 7, 8, 16] {
            let op = Op::attn_decode_gqa(group).unwrap();
            assert_eq!(op.wgsl.matches(&gqa_group_line(group)).count(), 1, "group {group}: the constant is not in the shader");
            assert!(op.key.starts_with(&format!("op_attn_decode_gqa{group}")), "{}", op.key);
        }
        assert_ne!(Op::attn_decode_gqa(2).unwrap().wgsl, Op::attn_decode_gqa(4).unwrap().wgsl);
        // the kernel keeps the bindings and the parameter words of the per-head kernel: the callers bind the same buffers
        let (old, new) = (Op::attn_decode().wgsl, Op::attn_decode_gqa(7).unwrap().wgsl);
        for line in old.lines().filter(|l| l.starts_with("@group(0) @binding(")) {
            assert!(new.lines().any(|l| l == line), "the grouped kernel lost the binding: {line}");
        }
        assert_eq!(gqa_shared_bytes(16), 16384);
        // off by default (it measured slower): without the request nothing is tried, whatever the shape
        assert!(!gqa_wanted(7, 16384, false, false) && !gqa_wanted(2, 16384, false, false) && !gqa_wanted(7, 16384, false, true), "the grouped kernel is off unless it is asked for");
        // asked for
        assert!(!gqa_wanted(1, 16384, true, false), "plain multi-head attention keeps the per-head kernel");
        assert!(gqa_wanted(2, 16384, true, false) && gqa_wanted(7, 16384, true, false) && gqa_wanted(16, 16384, true, false));
        assert!(!gqa_wanted(17, 1 << 20, true, false), "a group the kernel is not built for");
        assert!(!gqa_wanted(16, 16383, true, false) && gqa_wanted(8, 8192, true, false) && !gqa_wanted(8, 8191, true, false), "the shared memory of the device");
        assert!(!gqa_wanted(7, 16384, true, true), "a switch that keeps the per-head kernel wins over the request");
        // the verdict of the check against the per-head kernel (plant 6)
        assert!(gqa_check_verdict(0.0).is_ok() && gqa_check_verdict(1e-6).is_ok());
        assert!(gqa_check_verdict(1e-3).is_err() && gqa_check_verdict(f32::INFINITY).is_err() && gqa_check_verdict(f32::NAN).is_err());
    }

    // Groups of 2, 3, 4, 7, 8 and 16 query heads; head sizes 32, 64, 96 (not a power of two), 128 and 256 (above the pairs a workgroup has lanes
    // for). Positions around the 16-position round of the scores (15, 16, 17, 31, 32, 33), one position, more positions than threads, and
    // windows: not reached yet, starting inside the cache, of one position, and crossing a round.
    fn gqa_cases() -> Vec<Case> {
        let g2 = AttnShape { n_head: 16, n_kv: 8, head_dim: 128, max_ctx: 160 };
        let g3 = AttnShape { n_head: 9, n_kv: 3, head_dim: 64, max_ctx: 200 };
        let g4 = AttnShape { n_head: 4, n_kv: 1, head_dim: 256, max_ctx: 150 };
        let g7 = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 400 };
        let g8 = AttnShape { n_head: 16, n_kv: 2, head_dim: 96, max_ctx: 150 };
        let g16 = AttnShape { n_head: 32, n_kv: 2, head_dim: 32, max_ctx: 100 };
        let c = |sh, pos, window| Case { sh, pos, window, qs: 2.0 };
        vec![
            c(g7, 0, None),
            c(g7, 15, None),
            c(g7, 16, None),
            c(g7, 17, None),
            c(g7, 130, None),
            c(g7, 399, None),
            c(g7, 300, Some(64)),
            c(g7, 10, Some(64)),
            c(g7, 50, Some(1)),
            c(g2, 31, None),
            c(g2, 150, Some(33)),
            c(g3, 32, None),
            c(g3, 199, Some(17)),
            c(g4, 140, None),
            c(g4, 149, Some(100)),
            c(g8, 33, None),
            c(g8, 129, Some(100)),
            c(g16, 99, None),
            c(g16, 70, Some(48)),
            // huge scores: the softmax must subtract the maximum of its own head
            Case { sh: g7, pos: 200, window: None, qs: 2000.0 },
        ]
    }

    /// Every case on the grouped kernel (`bug`: a text bug of the table, for the planted-bug test) against the exact reference and the CPU
    /// engine, and against the per-head kernel on the same data. Returns the three worst errors.
    fn gqa_check(dev: &GpuDevice, cases: &[Case], unrolled: bool, bug: Option<&str>) -> (f64, f64, f64) {
        let old = Op::attn_decode();
        let (mut ex, mut cp, mut ko) = (0f64, 0f64, 0f64);
        for (i, c) in cases.iter().enumerate() {
            let op = match bug {
                Some(tag) => Op::attn_decode_gqa_bug(c.sh.group(), unrolled, tag),
                None => Op::attn_decode_gqa_form(c.sh.group(), unrolled).unwrap(),
            };
            let seed = 700 + i as u64 * 10;
            let att = Attention::new_grouped(dev, &op, c.sh).unwrap();
            assert!(att.is_grouped() && att.call.groups == [c.sh.n_kv, 1, 1]);
            let (e1, e2, got) = run_case_att(dev, &att, c, seed);
            let (_, _, base) = run_case_att(dev, &Attention::new(dev, &old, c.sh).unwrap(), c, seed);
            let e3 = got.iter().zip(&base).map(|(a, b)| if a.is_nan() || b.is_nan() { f64::INFINITY } else { (*a as f64 - *b as f64).abs() }).fold(0.0, f64::max);
            if bug.is_none() {
                println!("  case {i} (unrolled {unrolled}): heads {}/{} hd {} pos {} window {:?}: exact {e1:.3e}, cpu {e2:.3e}, per-head kernel {e3:.3e}", c.sh.n_head, c.sh.n_kv, c.sh.head_dim, c.pos, c.window);
            }
            ex = ex.max(e1);
            cp = cp.max(e2);
            ko = ko.max(e3);
        }
        (ex, cp, ko)
    }

    fn gqa_attention(dev: &GpuDevice) {
        for unrolled in [true, false] {
            let (ex, cp, ko) = gqa_check(dev, &gqa_cases(), unrolled, None);
            println!("grouped decode attention (unrolled {unrolled}): worst error vs exact {ex:.3e}, vs CPU engine {cp:.3e}, vs the per-head kernel {ko:.3e}");
            assert!(ex < TOL && cp < TOL, "grouped attention (unrolled {unrolled}) error vs exact {ex:e}, vs CPU engine {cp:e}");
            assert!(ko < TOL, "the grouped kernel (unrolled {unrolled}) differs from the per-head kernel by {ko:e}");
        }
        // an op built for another group is refused instead of computing other heads
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 16 };
        assert!(Attention::new_grouped(dev, &Op::attn_decode_gqa(2).unwrap(), sh).is_err());
        assert!(Attention::new_grouped(dev, &Op::attn_decode(), sh).is_err());
    }

    /// kv_write and the two attentions of a model (all the positions, and a sliding window), one submission per token as a model does it.
    /// Returns the worst error of each against the exact reference.
    fn gqa_pair_loop(dev: &GpuDevice, att: &Attention, local: &Attention, count: usize, window: u32) -> (f64, f64) {
        let sh = att.shape;
        let (hd, kv_dim, ctx, n) = (sh.head_dim as usize, sh.kv_dim() as usize, sh.max_ctx as usize, (sh.n_head * sh.head_dim) as usize);
        assert!(count <= ctx);
        let cache = KvCache::new(dev, sh).unwrap();
        let kw = KvWrite::new(dev, &Op::kv_write(), sh).unwrap();
        let (mut kc, mut vc) = (vec![0u16; ctx * kv_dim], vec![0u16; ctx * kv_dim]);
        let (oa, ob) = (dev.create_storage(n as u64 * 4, "t.out").unwrap(), dev.create_storage(n as u64 * 4, "t.out2").unwrap());
        let (mut wa, mut wb) = (0f64, 0f64);
        for pos in 0..count {
            let kk = pack::gen_x(kv_dim, 3900 + pos as u64);
            let vv = pack::gen_x(kv_dim, 4900 + pos as u64);
            for i in 0..kv_dim {
                kc[pos * kv_dim + i] = f32_to_f16(kk[i]);
                vc[pos * kv_dim + i] = f32_to_f16(vv[i]);
            }
            let q: Vec<f32> = pack::gen_x(n, 5900 + pos as u64);
            let (kb, vb, qb) = (dev.storage_from_f32(&kk, "t.kk").unwrap(), dev.storage_from_f32(&vv, "t.vv").unwrap(), dev.storage_from_f32(&q, "t.q").unwrap());
            kw.set_position(dev, pos as u32).unwrap();
            att.set_position(dev, pos as u32, None).unwrap();
            local.set_position(dev, pos as u32, Some(window)).unwrap();
            let steps = [
                kw.call.step(&[&kb, &vb, &cache.k, &cache.v]),
                att.call.step(&[&qb, &cache.k, &cache.v, &att.scores, &oa]),
                local.call.step(&[&qb, &cache.k, &cache.v, &local.scores, &ob]),
            ];
            dev.run_steps(&steps, 1, DEFAULT_TIMEOUT).unwrap();
            let t0 = (pos + 1).saturating_sub(window as usize);
            for (out, from, worst) in [(&oa, 0, &mut wa), (&ob, t0, &mut wb)] {
                let got = dev.read_back_f32(out, n, DEFAULT_TIMEOUT).unwrap();
                for h in 0..sh.n_head as usize {
                    let want = exact_head(&q, &kc, &vc, &sh, h, from, pos + 1 - from);
                    for d in 0..hd {
                        let g = got[h * hd + d];
                        *worst = worst.max(if g.is_nan() { f64::INFINITY } else { (g as f64 - want[d]).abs() });
                    }
                }
            }
        }
        (wa, wb)
    }

    /// The software adapter compiles and runs slowly (measured on the 2-core development machine: about half a minute per grouped
    /// pipeline of a large group and seconds per job), so its test is ONE test on one device with FOUR small pipelines (the per-head
    /// kernel, kv_write, and the 2:1 grouped kernel in the form a model uses and with loops) and about twenty small jobs. All the groups,
    /// the large shapes, every text bug and the long loops are in the `real_adapter` tests. What it covers:
    /// - the choice of `auto` (`auto_with`): the per-head kernel by default and when a switch is set; asked for, the grouped kernel after
    ///   its check against the per-head kernel, and its twin, as a model builds them;
    /// - a decode loop of 18 tokens with both (all the positions, and a window of 5) in one submission per token, against the exact
    ///   reference: it crosses the first round of 16 positions and the start of the window (catches the plants 1 to 5; only the window
    ///   half catches 3);
    /// - one case with huge scores in the form a model uses, and one case of the form with loops (a window that crosses a round), each
    ///   against the exact reference and the CPU engine.
    #[test]
    fn a77_gqa_software_adapter() {
        let Some(dev) = open_or_skip(&AdapterSelector::Software, "software") else { return };
        let dev: &GpuDevice = &dev;
        let sh = AttnShape { n_head: 4, n_kv: 2, head_dim: 32, max_ctx: 24 };
        // off by default, and a switch wins over the request: the per-head kernel, nothing of the grouped one compiled
        for (asked, off) in [(false, false), (true, true)] {
            let plain = Attention::auto_with(dev, sh, asked, off).unwrap();
            assert!(!plain.is_grouped() && plain.call.groups == [4, 1, 1], "asked {asked}, switched off {off}: the per-head kernel must stay");
        }
        let att = Attention::auto_with(dev, sh, true, false).unwrap();
        assert!(att.is_grouped() && att.call.groups == [2, 1, 1], "a 2:1 shape must get the grouped kernel when it is asked for");
        let local = att.twin(dev).unwrap();
        assert!(local.is_grouped() && local.call.groups == att.call.groups);
        let (a, b) = gqa_pair_loop(dev, &att, &local, 18, 5);
        println!("grouped decode loop worst error {a:.3e}, with a window {b:.3e}");
        assert!(a < 1e-3 && b < 1e-3, "grouped decode loop error {a:e}, with a window {b:e}");

        let (ex, cp, _) = run_case_att(dev, &att, &Case { sh, pos: 21, window: None, qs: 2000.0 }, 810);
        assert!(ex < TOL && cp < TOL, "grouped attention with huge scores: error vs exact {ex:e}, vs CPU engine {cp:e}");
        let other = Attention::new_grouped(dev, &Op::attn_decode_gqa_form(2, gqa_loops_kept()).unwrap(), sh).unwrap();
        let (ex, cp, _) = run_case_att(dev, &other, &Case { sh, pos: 20, window: Some(18), qs: 2.0 }, 820);
        assert!(ex < TOL && cp < TOL, "grouped attention in its other form: error vs exact {ex:e}, vs CPU engine {cp:e}");

        // refused before anything is compiled: a kernel built for another group, and the per-head kernel run as a grouped one
        let g7 = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 16 };
        assert!(Attention::new_grouped(dev, &Op::attn_decode_gqa(2).unwrap(), g7).is_err() && Attention::new_grouped(dev, &Op::attn_decode(), g7).is_err());
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn a77_gqa_real_adapter_attention() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        gqa_attention(&dev);
    }

    /// The text bugs of the table, one at a time, on the 7:1 shape (two KV heads, four position groups in the V sum): each must exceed the
    /// tolerance. The kernel without a bug is checked first: a bug proves something only when the base is right. `forms`: the unrolled
    /// form, the one with loops, or both. Real adapter only (two pipelines per bug and form are too slow on the software adapter).
    fn gqa_planted_bugs_fail(dev: &GpuDevice, forms: &[bool]) {
        let g7 = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 400 };
        let cases = [
            Case { sh: g7, pos: 0, window: None, qs: 2.0 },
            Case { sh: g7, pos: 130, window: None, qs: 2.0 },
            Case { sh: g7, pos: 300, window: Some(64), qs: 2.0 },
            Case { sh: g7, pos: 200, window: None, qs: 2000.0 },
        ];
        for &unrolled in forms {
            let (ex, cp, ko) = gqa_check(dev, &cases, unrolled, None);
            assert!(ex < TOL && cp < TOL && ko < TOL, "the kernel without a planted bug is already wrong ({ex:e} / {cp:e} / {ko:e}): the bugs below would prove nothing");
            for (tag, _, _) in GQA_TEXT_BUGS {
                let (ex, cp, ko) = gqa_check(dev, &cases, unrolled, Some(*tag));
                assert!(ex >= TOL || cp >= TOL, "planted bug '{tag}' (unrolled {unrolled}) was not detected against the references (errors {ex:e} / {cp:e})");
                assert!(ko >= TOL, "planted bug '{tag}' (unrolled {unrolled}) was not detected against the per-head kernel ({ko:e})");
                println!("planted bug '{tag}' (unrolled {unrolled}) detected (errors {ex:.2e} / {cp:.2e} / {ko:.2e})");
            }
        }
        // the group constant left at 1 with one workgroup per KV head (plant 5): the heads after the first n_kv are never written
        let raw = Op::from("op_attn_decode_gqa_unpatched", &gqa_unroll(&include_str!("shaders/attn_decode_gqa.wgsl").replace("\r\n", "\n"), 1));
        let att = Attention::build(dev, &raw, g7, g7.n_kv, true).unwrap();
        let (ex, cp, _) = run_case_att(dev, &att, &cases[1], 700);
        assert!(ex >= TOL || cp >= TOL, "the unpatched group constant was not detected (errors {ex:e} / {cp:e})");
        println!("planted bug 'group_not_patched' detected (errors {ex:.2e} / {cp:.2e})");
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn a77_gqa_real_adapter_planted_bugs() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        gqa_planted_bugs_fail(&dev, &[true, false]);
    }

    /// kv_write token by token and the grouped attention, over many positions: all of them, and a sliding window that starts to move at
    /// position 24 (the two attentions of a model, `attn` and `attn_local`, built as `GpuModel` builds them: `auto` and its twin).
    fn gqa_decode_loop(dev: &GpuDevice) -> (f64, f64) {
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 96 };
        assert!(!Attention::auto_with(dev, sh, false, false).unwrap().is_grouped(), "the grouped kernel is off unless it is asked for");
        let att = Attention::auto_with(dev, sh, true, false).unwrap();
        assert!(att.is_grouped(), "a 7:1 shape must get the grouped kernel when it is asked for");
        let local = att.twin(dev).unwrap();
        assert!(local.is_grouped() && local.call.groups == att.call.groups);
        let llama = AttnShape { n_head: 32, n_kv: 8, head_dim: 64, max_ctx: 48 };
        let a = decode_loop_with(dev, &att, 96, None).max(decode_loop_with(dev, &Attention::auto_with(dev, llama, true, false).unwrap(), 48, None));
        let b = decode_loop_with(dev, &local, 96, Some(24));
        // plain multi-head attention keeps the per-head kernel
        let mha = AttnShape { n_head: 8, n_kv: 8, head_dim: 64, max_ctx: 16 };
        let plain = Attention::auto_with(dev, mha, true, false).unwrap();
        assert!(!plain.is_grouped() && plain.call.groups == [8, 1, 1] && !plain.twin(dev).unwrap().is_grouped());
        (a, b)
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn a77_gqa_real_adapter_decode_loop() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        let (a, b) = gqa_decode_loop(&dev);
        println!("grouped decode loop worst error {a:.3e}, with a window {b:.3e}");
        assert!(a < 1e-3 && b < 1e-3, "grouped decode loop error {a:e}, with a window {b:e}");
    }

    /// The check that `Attention::auto` runs before it uses the grouped kernel: the right kernel passes, every text bug that the check data
    /// can show is refused, and so is a kernel built for another group. Real adapter only.
    fn gqa_selfcheck_works(dev: &GpuDevice) {
        let plain = Op::attn_decode();
        for sh in [AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 4096 }, AttnShape { n_head: 4, n_kv: 1, head_dim: 256, max_ctx: 8 }] {
            gqa_selfcheck(dev, &plain, &Op::attn_decode_gqa(sh.group()).unwrap(), sh).unwrap_or_else(|e| panic!("the right kernel was refused: {e}"));
        }
        let sh = AttnShape { n_head: 14, n_kv: 2, head_dim: 64, max_ctx: 4096 };
        let good = Op::attn_decode_gqa(7).unwrap();
        // a few of the text bugs (the check data has small scores, so the two that only show with huge scores are left to the kernel tests)
        for tag in ["neighbour_query", "last_head_v_dropped", "window_start_late", "k_halves_swapped", "inverse_of_first_head", "group_partials_dropped"] {
            let bad = Op::attn_decode_gqa_bug(7, !gqa_loops_kept(), tag);
            assert!(gqa_selfcheck(dev, &plain, &bad, sh).is_err(), "the check accepted the kernel with the bug '{tag}'");
        }
        assert!(gqa_selfcheck(dev, &plain, &good, sh).is_ok());
        assert!(gqa_selfcheck(dev, &plain, &Op::attn_decode_gqa(2).unwrap(), sh).is_err(), "a kernel built for another group");
    }

    #[test]
    #[ignore = "needs a real GPU: BURITI_TEST_ADAPTER=<selector> selects the adapter (default: best)"]
    fn a77_gqa_real_adapter_selfcheck() {
        let Some(dev) = open_or_skip(&selector(), "real") else { return };
        gqa_selfcheck_works(&dev);
    }
}
