//! The wgpu side of `gpu::fast`: the variants, their proof on small data, the timing, the fused dispatches and the bench.

use super::{add_entry, begin_report, log_line, note_report, pick, plant, switched_off, Cand, Entry, FastBench, FastPoint};
use crate::gpu::device::{Caps, GpuBuffer, GpuDevice, Step};
use crate::gpu::gemm::{self, GemmKernel, GemmParams};
use crate::gpu::kernels::grid_2d;
use crate::gpu::matvec::{self, upload_matrix, GpuMatrix, MvKernel};
use crate::gpu::pack;
use crate::gpu::select::AdapterSelector;
use crate::native::gguf::Dtype;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub type MvEntry = (Dtype, MvKernel, Arc<wgpu::ComputePipeline>);
pub type GemmEntry = (Dtype, GemmKernel, Arc<wgpu::ComputePipeline>);

/// A probe or a timing pass is a few milliseconds of work: a GPU that needs longer than this is hung.
const LIMIT: Duration = Duration::from_secs(20);
/// Wall-clock budget of one model load, compilation included; what does not fit keeps the plain kernel.
const LOAD_BUDGET: Duration = Duration::from_millis(1500);
/// Timing budget of ONE decision (a format and class): rounds stop here, but one full round always runs.
const RACE_BUDGET: Duration = Duration::from_millis(60);
const PASS_S: f64 = 0.002;
const ROUNDS: usize = 3;

fn yes(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

fn features(dev: &GpuDevice) -> String {
    format!("{}, f16 {}, subgroup {}, matrix instructions {}", dev.report.backend, yes(dev.caps.shader_f16), yes(dev.caps.subgroup), yes(dev.caps.coop_matrix))
}

// ------------------------------------------------------------------ variants: GEMM

pub(crate) const GEMM_VARIANTS: [&str; 5] = ["nz", "pk", "split", "f16", "f16x"];
/// With the matrix instructions of the GPU (`shaders/gemm_coop.wgsl`). `coop_t` reads the memory the other way round: only the bench tries it.
pub(crate) const COOP_VARIANTS: [&str; 2] = ["coop", "coop_t"];

/// Formats that add a minimum to every weight.
fn has_min(d: Dtype) -> bool {
    matches!(d, Dtype::Q4_1 | Dtype::Q5_1 | Dtype::Q4K | Dtype::Q5K)
}

const BYTE_HELPERS: &str = "fn byte_of(word: u32, k: u32) -> u32 {
    return (word << (24u - 8u * k)) >> 24u;
}
fn sbyte_of(word: u32, k: u32) -> i32 {
    return bitcast<i32>(word << (24u - 8u * k)) >> 24u;
}
";

fn section(all: &str, name: &str) -> Result<String, String> {
    let marker = format!("//@@ {name}\n");
    let start = all.find(&marker).ok_or_else(|| format!("no packed decoder for {name}"))? + marker.len();
    let end = all[start..].find("//@@ ").map_or(all.len(), |e| start + e);
    Ok(all[start..end].to_string())
}

/// The types and conversions of a variant: (shared word of the quants, shared activation vector, arithmetic vector, functions).
fn tile_types(d: Dtype, base: &str) -> String {
    let unpack = if d == Dtype::F16 { "vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y))" } else { "vec4<f32>(unpack4xI8(q))" };
    let half = if d == Dtype::F16 { format!("vec4<f16>({unpack})") } else { "vec4<f16>(unpack4xI8(q))".to_string() };
    let f32_x = "alias XS = vec4<f32>;\nalias AT = vec4<f32>;\nfn encx(v: vec4<f32>) -> XS {\n    return v;\n}\nfn decx(v: XS) -> AT {\n    return v;\n}\n";
    match base {
        "pk" => format!("alias WS = RQ;\nfn enc(q: RQ) -> WS {{\n    return q;\n}}\nfn dec(q: WS) -> vec4<f32> {{\n    return {unpack};\n}}\n{f32_x}"),
        "split" => format!("alias WS = vec4<f32>;\nfn enc(q: RQ) -> WS {{\n    return {unpack};\n}}\nfn dec(v: WS) -> vec4<f32> {{\n    return v;\n}}\n{f32_x}"),
        "f16" => format!("alias WS = vec4<f16>;\nfn enc(q: RQ) -> WS {{\n    return {half};\n}}\nfn dec(v: WS) -> vec4<f32> {{\n    return vec4<f32>(v);\n}}\n{f32_x}"),
        _ => format!("alias WS = vec4<f16>;\nalias XS = vec4<f16>;\nalias AT = vec4<f16>;\nfn enc(q: RQ) -> WS {{\n    return {half};\n}}\nfn dec(v: WS) -> vec4<f16> {{\n    return v;\n}}\nfn encx(v: vec4<f32>) -> XS {{\n    return vec4<f16>(v);\n}}\nfn decx(v: XS) -> AT {{\n    return v;\n}}\n"),
    }
}

fn split_wide(variant: &str) -> (&str, bool) {
    match variant.strip_suffix("_wide") {
        Some(b) => (b, true),
        None => (variant, false),
    }
}

/// The kernel of a prefill variant: `plain`, `nz`, or `pk`/`split`/`f16`/`f16x`, the last four also with `_wide`.
pub(crate) fn gemm_kernel(d: Dtype, variant: &str) -> Result<GemmKernel, String> {
    let (base, wide) = split_wide(variant);
    let mut plain = GemmKernel::new(d)?;
    match base {
        "plain" if !wide => return Ok(plain),
        "nz" if !wide => {
            plain.key.push_str("_nz");
            plain.zero_init = false;
            return Ok(plain);
        }
        "pk" | "split" | "f16" | "f16x" => {}
        "coop" | "coop_t" if !wide => {}
        _ => return Err(format!("unknown prefill variant '{variant}'")),
    }
    if d == Dtype::F32 {
        return Err("F32 weights have nothing to pack".into());
    }
    let nbuf = pack::array_row_bytes(d, pack::col_multiple(d)).len();
    let mut decoder = section(&include_str!("../shaders/gemm_fast_decoders.wgsl").replace("\r\n", "\n"), pack::name(d))?;
    if plant(8) {
        decoder = decoder.replace(" ^ 0x80808080u", "");
    }
    if base.starts_with("coop") {
        return Ok(coop_kernel(d, variant, nbuf, &decoder));
    }
    let tm = if wide { 128u32 } else { gemm::TILE };
    let min = has_min(d);
    // the four groups of four columns, written out: a loop would get a bounds counter from the shader compiler (naga `force_loop_bounding`)
    let mut step = String::new();
    for g in 0..4u32 {
        step.push_str("        {\n");
        for j in 0..4u32 {
            step.push_str(&format!("            let x{j} = decx(xt[{}u + lid.x]);\n", g * 64 + j * 16));
        }
        for i in 0..4u32 {
            step.push_str(&format!("            let w{i} = dec(wt[ws + {}u]);\n", g + i * 4));
        }
        for i in 0..4u32 {
            step.push_str(&format!("            q{i} = q{i} + vec4<f32>(AT(dot(w{i}, x0), dot(w{i}, x1), dot(w{i}, x2), dot(w{i}, x3)));\n"));
        }
        if min {
            let sum = |j: u32| format!("x{j}.x + x{j}.y + x{j}.z + x{j}.w");
            step.push_str(&format!("            sx = sx + vec4<f32>(AT({}, {}, {}, {}));\n", sum(0), sum(1), sum(2), sum(3)));
        }
        step.push_str("        }\n");
    }
    let mut apply = String::new();
    for i in 0..4u32 {
        apply.push_str(&match (d == Dtype::F16, min) {
            (true, _) => format!("        a{i} = a{i} + q{i};\n"),
            (_, false) => format!("        a{i} = a{i} + sm[rs + {i}u].x * q{i};\n"),
            _ => format!("        a{i} = a{i} + sm[rs + {i}u].x * q{i} + sm[rs + {i}u].y * sx;\n"),
        });
    }
    let main = include_str!("../shaders/gemm_fast.wgsl")
        .replace("\r\n", "\n")
        // the header comment names the markers too: it goes first
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
        .replace("@X@", &nbuf.to_string())
        .replace("@Y@", &(nbuf + 1).to_string())
        .replace("@P@", &(nbuf + 2).to_string())
        .replace("@T@", &(nbuf + 3).to_string())
        .replace("@TM@", &tm.to_string())
        .replace("@WY@", &(tm / 4).to_string())
        .replace("@WN@", &(tm * 4).to_string())
        .replace("@STEP@\n", &step)
        .replace("@APPLY@\n", &apply);
    let enable = if base.starts_with("f16") { "enable f16;\n" } else { "" };
    Ok(GemmKernel { tile_rows: tm, zero_init: plant(6), dtype: d, key: format!("gemmf_{}_{variant}", pack::name(d)), wgsl: format!("{enable}{decoder}\n{BYTE_HELPERS}{}{main}\n", tile_types(d, base)) })
}

/// The tile with matrix instructions: `variant` is `coop` or `coop_t` (the same with the two memory orders exchanged).
fn coop_kernel(d: Dtype, variant: &str, nbuf: usize, decoder: &str) -> GemmKernel {
    let (row, col, st) = if variant == "coop" { ("coopLoadT", "coopLoad", "coopStoreT") } else { ("coopLoad", "coopLoadT", "coopStore") };
    let (mut init, mut step, mut store) = (String::new(), String::new(), String::new());
    for j in 0..8u32 {
        init.push_str(&format!("    var c{j} = {row}<CC>(&ot[0], 8u);\n"));
        let second = if plant(9) { 0 } else { 8 };
        for (a, k) in [("a0", 0), ("a1", second)] {
            step.push_str(&format!("        c{j} = coopMultiplyAdd({a}, {col}<CB>(&xt[{}u], 16u), c{j});\n", j * 128 + k));
        }
        store.push_str(&format!("    {st}(c{j}, &ot[oa + {}u], 64u);\n", j * 8));
    }
    let main = include_str!("../shaders/gemm_coop.wgsl")
        .replace("\r\n", "\n")
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
        .replace("@X@", &nbuf.to_string())
        .replace("@Y@", &(nbuf + 1).to_string())
        .replace("@P@", &(nbuf + 2).to_string())
        .replace("@T@", &(nbuf + 3).to_string())
        .replace("@LA@", row)
        .replace("@INIT@\n", &init)
        .replace("@STEP@\n", &step)
        .replace("@STORE@\n", &store);
    GemmKernel { tile_rows: gemm::TILE, zero_init: false, dtype: d, key: format!("gemmf_{}_{variant}", pack::name(d)), wgsl: format!("enable wgpu_cooperative_matrix;\n{decoder}\n{BYTE_HELPERS}{}{main}\n", tile_types(d, "pk")) }
}

/// Bytes of shared memory a prefill variant needs.
pub(crate) fn gemm_shared_bytes(d: Dtype, variant: &str) -> u32 {
    let (base, wide) = split_wide(variant);
    let tm = if wide { 128 } else { gemm::TILE };
    let (w, x) = match base {
        "pk" => (if d == Dtype::F16 { 8 } else { 4 }, 16),
        "f16" => (8, 16),
        "f16x" => (8, 8),
        "split" => (16, 16),
        "coop" | "coop_t" => return (1024 + 1024 + 4096) * 4,
        _ => return 2 * 256 * 16, // the plain tile
    };
    tm * 4 * w + 256 * x + tm * 8
}

/// Whether the adapter and the switches allow a prefill variant; `Err` says why not.
pub(crate) fn gemm_allowed(caps: &Caps, d: Dtype, variant: &str) -> Result<(), String> {
    let (base, wide) = split_wide(variant);
    if base.starts_with("f16") {
        if !caps.shader_f16 {
            return Err("no f16 on this adapter".into());
        }
        if switched_off("BURITI_NO_GPU_F16") {
            return Err("switched off".into());
        }
    }
    if base.starts_with("coop") {
        if switched_off("BURITI_NO_GPU_COOP") {
            return Err("switched off".into());
        }
        if !caps.coop_matrix || !caps.subgroup {
            return Err("no matrix instructions on this adapter".into());
        }
    }
    if (base == "split" && switched_off("BURITI_NO_GPU_SUBMIT_SPLIT")) || (base == "pk" && switched_off("BURITI_NO_GPU_U8")) || (wide && switched_off("BURITI_NO_GPU_WIDE")) {
        return Err("switched off".into());
    }
    let (threads, wy) = if wide { (512, 32) } else { (256, 16) };
    if (threads > caps.max_compute_invocations_per_workgroup || wy > caps.max_compute_workgroup_size_y) && !plant(5) {
        return Err(format!("needs a workgroup of {threads} threads"));
    }
    let need = gemm_shared_bytes(d, variant);
    if need > caps.max_compute_workgroup_storage_size {
        return Err(format!("needs {need} bytes of shared memory"));
    }
    Ok(())
}

// ------------------------------------------------------------------ variants: matrix by vector

const NIB: (&str, &str) = (
    "    return vec4<f32>(vec4<u32>((v >> sh) & 15u, (v >> (sh + 8u)) & 15u, (v >> (sh + 16u)) & 15u, (v >> (sh + 24u)) & 15u));\n",
    "    return vec4<f32>(unpack4xU8((v >> sh) & 0x0F0F0F0Fu));\n",
);
const BITS4: (&str, &str) = (
    "    return vec4<f32>(vec4<u32>(((v >> sh) & 1u) << 4u, ((v >> (sh + 1u)) & 1u) << 4u, ((v >> (sh + 2u)) & 1u) << 4u, ((v >> (sh + 3u)) & 1u) << 4u));\n",
    "    let t = v >> sh;\n    return vec4<f32>(unpack4xU8(((t & 1u) << 4u) | ((t & 2u) << 11u) | ((t & 4u) << 18u) | ((t & 8u) << 25u)));\n",
);
const HBIT: (&str, &str) = (
    "    return vec4<f32>(vec4<u32>((t & 1u) << 4u, ((t >> 8u) & 1u) << 4u, ((t >> 16u) & 1u) << 4u, ((t >> 24u) & 1u) << 4u));\n",
    "    return vec4<f32>(unpack4xU8((t & 0x01010101u) << 4u));\n",
);
const B4: (&str, &str) = ("    return vec4<f32>(vec4<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u)) - vec4<f32>(32.0);\n", "    return vec4<f32>(unpack4xU8(v)) - vec4<f32>(32.0);\n");
const I8X4: (&str, &str) = (
    "    return vec4<f32>(vec4<i32>(bitcast<i32>(v << 24u) >> 24u, bitcast<i32>(v << 16u) >> 24u, bitcast<i32>(v << 8u) >> 24u, bitcast<i32>(v) >> 24u));\n",
    "    return vec4<f32>(unpack4xI8(v));\n",
);

/// The byte extractions of a kernel through the WGSL built-ins (one conversion on hardware with 8-bit types, the same shifts elsewhere).
fn patch_u8(src: &str) -> Result<String, String> {
    let mut out = src.to_string();
    let mut n = 0;
    for (from, to) in [NIB, BITS4, HBIT, B4, I8X4] {
        if out.contains(from) {
            out = out.replacen(from, to, 1);
            n += 1;
        }
    }
    if n == 0 {
        return Err("this kernel extracts no bytes".into());
    }
    Ok(out)
}

const MAIN_ARGS: &str = "@builtin(num_workgroups) nwg: vec3<u32>) {";
const SG_ARGS: &str = "@builtin(num_workgroups) nwg: vec3<u32>, @builtin(subgroup_invocation_id) sgi: u32, @builtin(subgroup_id) sgid: u32, @builtin(num_subgroups) nsg: u32) {";
const TAIL_MULTI: &str = "    for (var r = 0u; r < ROWS; r = r + 1u) {\n        scratch[r * WG + lid.x] = acc[r];\n";
const TAIL_SINGLE: &str = "    scratch[lid.x] = acc;\n";
/// The final sums with subgroup operations: each subgroup adds its own lanes, its first lane stores the partial sum, one barrier, and thread r
/// adds the partial sums of row r. The tree of the plain kernel needs log2(WG) barriers.
const SG_MULTI: &str = "    for (var r = 0u; r < ROWS; r = r + 1u) {
        let v = subgroupAdd(acc[r]);
        if (sgi == 0u) { scratch[sgid * ROWS + r] = v; }
    }
    workgroupBarrier();
    if (lid.x < ROWS && row0 + lid.x < rows) {
        var t = 0.0;
        for (var g = 0u; g < nsg; g = g + 1u) { t = t + scratch[g * ROWS + lid.x]; }
        y[p[2] + row0 + lid.x] = t;
    }
}
";
const SG_SINGLE: &str = "    let v = subgroupAdd(acc);
    if (sgi == 0u) { scratch[sgid] = v; }
    workgroupBarrier();
    if (lid.x == 0u && row < rows) {
        var t = 0.0;
        for (var g = 0u; g < nsg; g = g + 1u) { t = t + scratch[g]; }
        y[p[2] + row] = t;
    }
}
";

fn once(src: &str, what: &str) -> Result<usize, String> {
    match src.matches(what).count() {
        1 => Ok(src.find(what).unwrap_or(0)),
        n => Err(format!("internal error: '{}' appears {n} times in the kernel", what.lines().next().unwrap_or("").trim())),
    }
}

fn patch_sg(src: &str) -> Result<String, String> {
    once(src, MAIN_ARGS)?;
    let (at, tail) = if src.contains(TAIL_MULTI) { (once(src, TAIL_MULTI)?, SG_MULTI) } else { (once(src, TAIL_SINGLE)?, SG_SINGLE) };
    Ok(format!("{}{tail}", &src[..at]).replace(MAIN_ARGS, SG_ARGS))
}

/// F16 weights read as `vec4<f16>` instead of `unpack2x16float` of the raw words.
fn patch_f16(src: &str) -> Result<String, String> {
    const DECL: &str = "var<storage, read> w: array<vec4<u32>>;";
    const START: &str = "            let q = w[base + i];\n";
    const END: &str = "            acc += dot(vec4<f32>(a, b), x[2u * i]) + dot(vec4<f32>(c, d), x[2u * i + 1u]);\n";
    once(src, DECL)?;
    let (a, b) = (once(src, START)?, once(src, END)? + END.len());
    let body = "            acc += dot(vec4<f32>(w[2u * (base + i)]), x[2u * i]) + dot(vec4<f32>(w[2u * (base + i) + 1u]), x[2u * i + 1u]);\n";
    Ok(format!("enable f16;\n{}{body}{}", &src[..a], &src[b..]).replace(DECL, "var<storage, read> w: array<vec4<f16>>;"))
}

/// The kernel of a generation variant: `plain` or `lanes` (the kernels of `matvec`), or those with `nz`, `u8`, `sg`, `f16` joined by `_`
/// (`sg_u8`, `lanes_u8`, `f16_sg`...). Everything but `plain` and `lanes` runs without the clear of the shared memory.
pub(crate) fn mv_kernel(d: Dtype, variant: &str) -> Result<MvKernel, String> {
    let (lanes, rest) = match variant.strip_prefix("lanes") {
        Some(r) => (true, r),
        None => (false, variant),
    };
    let mut k = if lanes { MvKernel::lanes(d).ok_or_else(|| format!("{} has no short-row kernel", pack::name(d)))?? } else { MvKernel::new(d, pack::DEFAULT_WG)? };
    if matches!(rest, "" | "plain") {
        return Ok(k);
    }
    k.wgsl = k.wgsl.replace("\r\n", "\n"); // the patches look for whole lines, and a checkout on Windows can bring the shaders with CRLF
    for part in rest.split('_').filter(|p| !p.is_empty()) {
        k.wgsl = match part {
            "nz" => k.wgsl,
            "u8" => patch_u8(&k.wgsl)?,
            "sg" if !lanes => patch_sg(&k.wgsl)?,
            "f16" if d == Dtype::F16 => patch_f16(&k.wgsl)?,
            _ => return Err(format!("unknown matvec variant '{variant}' for {}", pack::name(d))),
        };
    }
    k.key = format!("{}_{variant}", k.key);
    k.zero_init = false;
    Ok(k)
}

/// The variants of the bench, the kernel used today first.
pub(crate) fn mv_variants(d: Dtype, short: bool) -> Vec<&'static str> {
    let mut v = match d {
        Dtype::F32 => vec!["plain", "nz", "sg"],
        Dtype::F16 => vec!["plain", "nz", "f16", "sg", "f16_sg"],
        _ => vec!["plain", "nz", "u8", "sg", "sg_u8"],
    };
    if short && matches!(d, Dtype::Q5_0 | Dtype::Q8_0) {
        v.splice(0..0, ["lanes", "lanes_nz", "lanes_u8"]);
    }
    v
}

pub(crate) fn mv_allowed(caps: &Caps, variant: &str) -> Result<(), String> {
    for part in variant.split('_') {
        let (off, missing) = match part {
            "f16" => ("BURITI_NO_GPU_F16", (!caps.shader_f16).then_some("no f16 on this adapter")),
            "sg" => ("BURITI_NO_GPU_SUBGROUP", (!caps.subgroup).then_some("no subgroups on this adapter")),
            "u8" => ("BURITI_NO_GPU_U8", None),
            _ => continue,
        };
        if let Some(m) = missing {
            return Err(m.into());
        }
        if switched_off(off) {
            return Err("switched off".into());
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ proof on small data

/// A value no kernel writes: a dispatch that leaves an output untouched is then a huge error, not an old right answer.
const POISON: f32 = 1e30;

fn worst(y: &[f32], refs: &[(f64, f64)]) -> f64 {
    let mut max = 0f64;
    for (v, (dot, abs)) in y.iter().zip(refs) {
        let e = (*v as f64 - dot).abs() / abs.max(1e-30);
        if e.is_nan() {
            return f64::INFINITY;
        }
        max = max.max(e);
    }
    max
}

/// (dot, sum |w x|) of each row against each of the activation vectors of `x`, token by token.
fn references(d: Dtype, rows: usize, cols: usize, seed: u64, x: &[f32]) -> Vec<(f64, f64)> {
    let toks = x.len() / cols;
    let mut out = vec![(0f64, 0f64); toks * rows];
    let mut w = vec![0f32; cols];
    for r in 0..rows {
        crate::native::quant::dequant_row(d, &pack::gen_rows(d, r as u64, 1, cols, seed), &mut w);
        for t in 0..toks {
            let (mut dot, mut abs) = (0f64, 0f64);
            for (a, b) in w.iter().zip(&x[t * cols..(t + 1) * cols]) {
                let p = *a as f64 * *b as f64;
                dot += p;
                abs += p.abs();
            }
            out[t * rows + r] = (dot, abs);
        }
    }
    out
}

const SEED: u64 = 77;

/// A small synthetic matrix whose chunks have at most `chunk` rows (so the start offset of a chunk is proved too).
fn probe_matrix(dev: &GpuDevice, d: Dtype, rows: usize, cols: usize, chunk: u64) -> Result<GpuMatrix, String> {
    let source = move |s: u64, n: u64| pack::gen_rows(d, s, n, cols, SEED);
    upload_matrix(dev, d, rows as u64, cols as u64, &source, Some(pack::array_row_bytes(d, cols).iter().max().copied().unwrap_or(4) * chunk))
}

pub(crate) struct GemmProbe {
    m: GpuMatrix,
    gp: GemmParams,
    tp: GpuBuffer,
    x: GpuBuffer,
    y: GpuBuffer,
    refs: Vec<(f64, f64)>,
}

impl GemmProbe {
    /// More rows than the wide tile and more tokens than one tile, neither a multiple of them.
    const ROWS: usize = 150;
    const COLS: usize = 512;
    const TOKENS: usize = 70;

    pub fn new(dev: &GpuDevice, d: Dtype) -> Result<GemmProbe, String> {
        let m = probe_matrix(dev, d, Self::ROWS, Self::COLS, 135)?;
        let gp = gemm::gemm_params(dev, &m)?;
        let tp = gemm::token_count_buffer(dev)?;
        gemm::set_tokens(dev, &tp, Self::TOKENS as u32)?;
        let xv = pack::gen_x(Self::TOKENS * Self::COLS, 5);
        let refs = references(d, Self::ROWS, Self::COLS, SEED, &xv);
        Ok(GemmProbe { m, gp, tp, x: dev.storage_from_f32(&xv, "fast.x")?, y: dev.create_storage((refs.len() * 4) as u64, "fast.y")?, refs })
    }

    pub fn error(&self, dev: &GpuDevice, k: &GemmKernel, pipe: &wgpu::ComputePipeline) -> Result<f64, String> {
        dev.upload_f32(&self.y, 0, &vec![POISON; self.refs.len()])?;
        let st = gemm::gemm_steps_tiled(dev, pipe, k.tile_rows, &self.m, &self.gp, &self.x, &self.y, &self.tp, Self::TOKENS as u32)?;
        dev.run_steps(&st, 1, LIMIT)?;
        Ok(worst(&dev.read_back_f32(&self.y, self.refs.len(), LIMIT)?, &self.refs))
    }
}

pub(crate) struct MvProbe {
    m: GpuMatrix,
    x: GpuBuffer,
    y: GpuBuffer,
    refs: Vec<(f64, f64)>,
}

impl MvProbe {
    const ROWS: usize = 37;

    pub fn new(dev: &GpuDevice, d: Dtype) -> Result<MvProbe, String> {
        // 35 blocks of 32 (an odd number: the padded scale pairs) or 5 blocks of 256
        let cols = if pack::col_multiple(d) == 256 { 1280 } else { 1120 };
        let m = probe_matrix(dev, d, Self::ROWS, cols, 20)?;
        let xv = pack::gen_x(cols, 6);
        let refs = references(d, Self::ROWS, cols, SEED, &xv);
        Ok(MvProbe { m, x: dev.storage_from_f32(&xv, "fast.x")?, y: dev.create_storage((refs.len() * 4) as u64, "fast.y")?, refs })
    }

    pub fn error(&self, dev: &GpuDevice, k: &MvKernel, pipe: &wgpu::ComputePipeline) -> Result<f64, String> {
        dev.upload_f32(&self.y, 0, &vec![POISON; self.refs.len()])?;
        let st = matvec::steps(dev, k.rows_per_group, pipe, &[&self.m], &self.x, &self.y)?;
        dev.run_steps(&st, 1, LIMIT)?;
        Ok(worst(&dev.read_back_f32(&self.y, self.refs.len(), LIMIT)?, &self.refs))
    }
}

fn check_err(err: f64) -> Result<(), String> {
    if err <= pack::TOL {
        Ok(())
    } else {
        Err(format!("wrong result here: error {err:.1e}, limit {:.0e}", pack::TOL))
    }
}

// ------------------------------------------------------------------ timing

fn pass_seconds(dev: &GpuDevice, steps: &[Step], repeat: u32) -> Result<f64, String> {
    let t = dev.run_steps(steps, repeat, LIMIT)?;
    Ok(t.gpu_seconds.unwrap_or(t.wall_seconds) / repeat as f64)
}

/// Best time of each sequence over interleaved rounds (so a change of clock hits all of them), after one warm-up pass each. Every sequence gets
/// the same number of repetitions, about `pass_s` seconds of the first one. A sequence that fails has no time.
fn race(dev: &GpuDevice, seqs: &[Vec<Step>], rounds: usize, pass_s: f64, budget: Duration) -> Vec<Option<f64>> {
    let mut best: Vec<Option<f64>> = vec![Some(f64::INFINITY); seqs.len()];
    for (b, s) in best.iter_mut().zip(seqs) {
        if pass_seconds(dev, s, 1).is_err() {
            *b = None;
        }
    }
    let start = Instant::now();
    let Some(Ok(t1)) = seqs.first().map(|s| pass_seconds(dev, s, 1)) else { return vec![None; seqs.len()] };
    let repeat = ((pass_s / t1.max(1e-6)).ceil() as u32).clamp(1, 64);
    for _ in 0..rounds {
        for (b, s) in best.iter_mut().zip(seqs) {
            if let Some(v) = *b {
                *b = pass_seconds(dev, s, repeat).ok().map(|t| t.min(v));
            }
        }
        if start.elapsed() > budget {
            break;
        }
    }
    best
}

/// Decisions already taken by this process (adapter, kind, format, class), so that a second model does not pay for them again.
static DECIDED: Mutex<Option<HashMap<String, Entry>>> = Mutex::new(None);

fn decided(key: &str) -> Option<Entry> {
    DECIDED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(key).cloned())
}

fn remember(key: &str, e: &Entry) {
    DECIDED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key.to_string(), e.clone());
}

fn key_of(dev: &GpuDevice, what: &str) -> String {
    format!("{}|{}|{what}", dev.name(), dev.report.backend)
}

/// Tries `names` against the kernel in use (`base`, called `base_name`). `make` builds a kernel, `prove` returns its error, `steps` its timing
/// sequence. Returns the decision and, when it is not the kernel in use, the new one.
#[allow(clippy::too_many_arguments)]
fn decide<K: Clone>(
    dev: &GpuDevice,
    what: &str,
    base_name: &str,
    base: (K, Arc<wgpu::ComputePipeline>),
    names: &[String],
    allowed: &dyn Fn(&str) -> Result<(), String>,
    make: &dyn Fn(&str) -> Result<(K, Arc<wgpu::ComputePipeline>), String>,
    prove: &dyn Fn(&K, &wgpu::ComputePipeline) -> Result<f64, String>,
    time: &dyn Fn(&[(K, Arc<wgpu::ComputePipeline>)]) -> Vec<Option<f64>>,
    forced: bool,
    until: Instant,
) -> (Entry, Option<(K, Arc<wgpu::ComputePipeline>)>) {
    let mut cands = vec![Cand::new(base_name)];
    let mut built = vec![base];
    let mut slot = vec![0usize];
    for n in names {
        let r = allowed(n).and_then(|_| if Instant::now() > until && !forced { Err("no time left in this load".to_string()) } else { make(n) }).and_then(|(k, p)| {
            check_err(prove(&k, &p)?)?;
            Ok((k, p))
        });
        match r {
            Ok(b) => {
                slot.push(cands.len());
                built.push(b);
                cands.push(Cand::new(n));
            }
            Err(e) => cands.push(Cand::refused(n, e)),
        }
    }
    let win = if built.len() == 1 {
        0
    } else if forced {
        slot[1]
    } else {
        for (i, t) in time(&built).into_iter().enumerate() {
            match t.filter(|v| v.is_finite()) {
                Some(s) => cands[slot[i]].ms = Some(s * 1000.0),
                None => cands[slot[i]].note = "failed while it was timed".into(),
            }
        }
        // a failure in the middle of the timing leaves its error in the device: it belongs to the candidate, not to the model
        let _ = dev.check_health();
        pick(&cands)
    };
    let e = Entry { what: what.into(), choice: cands[win].name.clone(), cands };
    let new = if win == 0 { None } else { slot.iter().position(|&s| s == win).map(|i| built.swap_remove(i)) };
    (e, new)
}

// ------------------------------------------------------------------ choice: matrix by vector

/// The kernel the model uses for `m`: the short-row one of its format when it applies, else the general one.
pub fn find<'k>(m: &GpuMatrix, lanes_on: bool, kernels: &'k [MvEntry], lane_kernels: &'k [MvEntry]) -> Option<&'k MvEntry> {
    let short = m.cols <= matvec::LANES_MAX_COLS && lanes_on;
    short.then(|| lane_kernels.iter().find(|(d, _, _)| *d == m.dtype)).flatten().or_else(|| kernels.iter().find(|(d, _, _)| *d == m.dtype))
}

/// Matrices of one format and class to time on: several, about 24 MiB, so that the cache of the GPU does not hold them.
fn sample<'m>(mats: &[&'m GpuMatrix], d: Dtype, short: Option<bool>) -> Vec<&'m GpuMatrix> {
    let of: Vec<&GpuMatrix> = mats.iter().copied().filter(|m| m.dtype == d && short.is_none_or(|s| s == (m.cols <= matvec::LANES_MAX_COLS))).collect();
    let mut out = Vec::new();
    let mut bytes = 0;
    for m in of.iter().filter(|m| m.resident_bytes <= 48 << 20) {
        if bytes >= 24 << 20 || out.len() == 8 {
            break;
        }
        bytes += m.resident_bytes;
        out.push(*m);
    }
    if out.is_empty() {
        out.extend(of.into_iter().min_by_key(|m| m.resident_bytes));
    }
    out
}

/// Chooses the generation kernels of a model that was just uploaded. `kernels` and `lane_kernels` are the ones it would use without this
/// module; they are replaced only by variants that were proved and are faster. Never fails: the worst case is "nothing changes".
pub fn tune_matvec(dev: &GpuDevice, mats: &[&GpuMatrix], kernels: &mut [MvEntry], lane_kernels: &mut Vec<MvEntry>, lanes_on: bool) {
    begin_report(dev.name().to_string(), features(dev));
    if switched_off("BURITI_NO_GPU_FAST") {
        return note_report("plain, the alternatives are switched off");
    }
    if dev.report.software {
        return note_report("plain, software adapter");
    }
    let until = Instant::now() + LOAD_BUDGET;
    let general = kernels.to_vec();
    let forced = std::env::var("BURITI_GPU_FORCE_MV").ok().filter(|v| !v.is_empty());
    for (d, gk, gp) in &general {
        let d = *d;
        let mut probe: Option<Result<MvProbe, String>> = None;
        for short in [false, true] {
            let mine = sample(mats, d, Some(short));
            if mine.is_empty() || (short && !lanes_on) {
                continue; // without the short-row path `find` uses the general kernel for every matrix
            }
            let lane = lane_kernels.iter().position(|(ld, _, _)| *ld == d).filter(|_| short);
            let (base_name, base) = match lane {
                Some(i) => ("lanes", (lane_kernels[i].1.clone(), lane_kernels[i].2.clone())),
                None => ("plain", (gk.clone(), gp.clone())),
            };
            let what = format!("matvec {} {}", pack::name(d), if short { "short rows" } else { "long rows" });
            let make = |n: &str| -> Result<(MvKernel, Arc<wgpu::ComputePipeline>), String> {
                let k = mv_kernel(d, n)?;
                let p = k.pipeline(dev)?;
                Ok((k, p))
            };
            let key = key_of(dev, &what);
            let known = if forced.is_none() { decided(&key) } else { None };
            let new = if let Some(e) = known {
                add_entry(&e);
                if e.choice == base_name { None } else { make(&e.choice).ok() }
            } else {
                let probe = match probe.get_or_insert_with(|| MvProbe::new(dev, d)) {
                    Ok(p) => &*p,
                    Err(_) => continue,
                };
                let (Ok(x), Ok(y)) = (
                    dev.storage_from_f32(&pack::gen_x(mine.iter().map(|m| m.cols).max().unwrap_or(4) as usize, 6), "fast.x"),
                    dev.create_storage(mine.iter().map(|m| m.rows).max().unwrap_or(1) * 4, "fast.y"),
                ) else {
                    continue;
                };
                let names: Vec<String> = match &forced {
                    Some(f) => vec![f.clone()],
                    None => auto_mv(d, lane.is_some()).iter().map(|s| s.to_string()).collect(),
                };
                let (e, new) = decide(
                    dev,
                    &what,
                    base_name,
                    base,
                    &names,
                    &|n| mv_allowed(&dev.caps, n),
                    &make,
                    &|k, p| probe.error(dev, k, p),
                    &|built| match built.iter().map(|(k, p)| matvec::steps(dev, k.rows_per_group, p, &mine, &x, &y)).collect::<Result<Vec<_>, _>>() {
                        Ok(seqs) => race(dev, &seqs, ROUNDS, PASS_S, RACE_BUDGET),
                        Err(_) => vec![None; built.len()],
                    },
                    forced.is_some(),
                    until,
                );
                add_entry(&e);
                if forced.is_none() {
                    remember(&key, &e);
                }
                new
            };
            // a short row keeps ITS winner even when the general kernel of the format changes
            if short {
                let (k, p) = match (new, lane) {
                    (Some(n), _) => n,
                    (None, None) => (gk.clone(), gp.clone()),
                    (None, Some(_)) => continue,
                };
                match lane {
                    Some(i) => lane_kernels[i] = (d, k, p),
                    None => lane_kernels.push((d, k, p)),
                }
            } else if let Some((k, p)) = new {
                if let Some(slot) = kernels.iter_mut().find(|(kd, _, _)| *kd == d) {
                    *slot = (d, k, p);
                }
            }
        }
    }
    dev.clear_pool();
}

/// The variants worth compiling when a model is opened (each costs a compilation; the bench runs all of them).
pub(crate) fn auto_mv(d: Dtype, lanes: bool) -> Vec<&'static str> {
    match d {
        Dtype::F32 => vec!["nz", "sg"],
        Dtype::F16 => vec!["nz", "f16", "f16_sg"],
        _ if lanes => vec!["lanes_nz", "lanes_u8", "sg_u8"],
        _ => vec!["nz", "u8", "sg_u8"],
    }
}

// ------------------------------------------------------------------ choice: prefill

/// Multiply-adds of one timing pass over one matrix: the grid is cut so that a slow GPU does not need more than a few milliseconds.
const GEMM_WORK: u64 = 100_000_000;

/// The dispatch of one kernel over the first `rows` rows (a multiple of 128) of the first chunk of `m`.
fn cut_steps<'a>(dev: &GpuDevice, k: &GemmKernel, pipe: &'a wgpu::ComputePipeline, job: &'a (&'a GpuMatrix, GemmParams), x: &'a GpuBuffer, y: &'a GpuBuffer, tp: &'a GpuBuffer, t: u32, rows: u64) -> Result<Step<'a>, String> {
    let mut st = gemm::gemm_steps_tiled(dev, pipe, k.tile_rows, job.0, &job.1, x, y, tp, t)?;
    if st.is_empty() {
        return Err("gemm: a matrix without chunks".into());
    }
    let mut s = st.swap_remove(0);
    s.groups[0] = s.groups[0].min((rows / k.tile_rows as u64).max(1) as u32);
    Ok(s)
}

fn cut_rows(cols: u64, t: u64) -> u64 {
    (GEMM_WORK / (cols * t).max(1) / 128).max(1) * 128
}

/// Chooses the prefill kernels, after the plain pipelines were built, and writes the log line with every choice of this load. Never fails.
pub fn tune_gemm(dev: &GpuDevice, mats: &[&GpuMatrix], gemms: &mut [GemmEntry], t_cap: usize) {
    if !switched_off("BURITI_NO_GPU_FAST") && !dev.report.software {
        let until = Instant::now() + LOAD_BUDGET;
        for g in gemms.iter_mut() {
            if let Err(e) = tune_gemm_format(dev, mats, g, t_cap.clamp(1, 64), until) {
                add_entry(&Entry { what: format!("prefill {}", pack::name(g.0)), cands: vec![Cand::refused("plain", e)], choice: "plain".into() });
            }
        }
        dev.clear_pool();
    }
    if let Some(l) = log_line() {
        eprintln!("{l}");
    }
}

fn tune_gemm_format(dev: &GpuDevice, mats: &[&GpuMatrix], slot: &mut GemmEntry, t: usize, until: Instant) -> Result<(), String> {
    let d = slot.0;
    let what = format!("prefill {}", pack::name(d));
    let key = key_of(dev, &what);
    let make = |n: &str| -> Result<(GemmKernel, Arc<wgpu::ComputePipeline>), String> {
        let k = gemm_kernel(d, n)?;
        let p = k.pipeline(dev)?;
        Ok((k, p))
    };
    let forced = std::env::var("BURITI_GPU_FORCE_GEMM").ok().filter(|v| !v.is_empty());
    if forced.is_none() {
        if let Some(e) = decided(&key) {
            add_entry(&e);
            if e.choice != "plain" {
                let (k, p) = make(&e.choice)?;
                *slot = (d, k, p);
            }
            return Ok(());
        }
    }
    if !mats.iter().any(|m| m.dtype == d) {
        return Ok(()); // only the unused placeholders of a mixture-of-experts layer have this format
    }
    // the fast tiles read whole vectors of activations
    let mine: Vec<&GpuMatrix> = sample(mats, d, None).into_iter().filter(|m| m.cols % 16 == 0).take(3).collect();
    if mine.is_empty() || mats.iter().any(|m| m.dtype == d && m.cols % 16 != 0) {
        return Err("a matrix whose columns are not a multiple of 16".into());
    }
    let probe = GemmProbe::new(dev, d)?;
    let jobs = mine.iter().map(|m| Ok((*m, gemm::gemm_params(dev, m)?))).collect::<Result<Vec<_>, String>>()?;
    let cols = mine.iter().map(|m| m.cols).max().unwrap_or(16) as usize;
    let x = dev.storage_from_f32(&pack::gen_x(t * cols, 5), "fast.x")?;
    let y = dev.create_storage(mine.iter().map(|m| m.rows).max().unwrap_or(1) * t as u64 * 4, "fast.y")?;
    let tp = gemm::token_count_buffer(dev)?;
    gemm::set_tokens(dev, &tp, t as u32)?;
    let allowed = |n: &str| gemm_allowed(&dev.caps, d, n);
    let prove = |k: &GemmKernel, p: &wgpu::ComputePipeline| probe.error(dev, k, p);
    let time = |built: &[(GemmKernel, Arc<wgpu::ComputePipeline>)]| -> Vec<Option<f64>> {
        let seqs: Result<Vec<Vec<Step>>, String> =
            built.iter().map(|(k, p)| jobs.iter().map(|j| cut_steps(dev, k, p, j, &x, &y, &tp, t as u32, cut_rows(j.0.cols, t as u64))).collect::<Result<Vec<_>, String>>()).collect();
        match seqs {
            Ok(s) => race(dev, &s, ROUNDS, PASS_S, RACE_BUDGET),
            Err(_) => vec![None; built.len()],
        }
    };
    let base = (slot.1.clone(), slot.2.clone());
    let names: Vec<String> = match &forced {
        Some(f) => vec![f.clone()],
        None if d == Dtype::F32 => vec!["nz".into()],
        // first, so that a slow compiler does not eat its time
        None => COOP_VARIANTS[..dev.caps.coop_matrix as usize].iter().chain(&["nz", "pk", "split", "f16"]).map(|s| s.to_string()).collect(),
    };
    let (mut e, mut new) = decide(dev, &what, "plain", base.clone(), &names, &allowed, &make, &prove, &time, forced.is_some(), until);
    // the taller tile, only for the staging type that won
    if forced.is_none() && !matches!(e.choice.as_str(), "plain" | "nz" | "coop") {
        let wide = format!("{}_wide", e.choice);
        let now = new.clone().unwrap_or(base);
        let (e2, new2) = decide(dev, &what, &e.choice, now, &[wide], &allowed, &make, &prove, &time, false, until);
        e.cands.extend(e2.cands.into_iter().skip(1));
        e.choice = e2.choice;
        new = new2.or(new);
    }
    dev.check_health()?;
    add_entry(&e);
    if forced.is_none() {
        remember(&key, &e);
    }
    if let Some((k, p)) = new {
        *slot = (d, k, p);
    }
    Ok(())
}

// ------------------------------------------------------------------ several matrices in one dispatch

struct FusedItem {
    sig: String,
    pipe: Arc<wgpu::ComputePipeline>,
    groups: [u32; 3],
}

/// The combined dispatches a model can use: one per distinct group of matrices (Q/K/V, gate/up) that was proved and is faster.
#[derive(Default)]
pub struct FusedSet {
    items: Vec<FusedItem>,
}

/// The module-scope names of a WGSL text (its lines before the entry point).
fn module_names(head: &str) -> Vec<String> {
    head.lines()
        .filter_map(|l| {
            let l = l.trim_start();
            let rest = if let Some(r) = l.strip_prefix("fn ") {
                r
            } else if let Some(r) = l.strip_prefix("const ") {
                r
            } else if let Some(at) = l.find("var<") {
                &l[at + l[at..].find('>')? + 1..]
            } else {
                return None;
            };
            let name: String = rest.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            (!name.is_empty()).then_some(name)
        })
        .collect()
}

/// Adds `suffix` to every identifier of `src` that is in `names`, except members (`v.x`).
fn rename(src: &str, names: &[String], suffix: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len() + 256);
    let mut i = 0;
    while i < b.len() {
        let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        if !word(b[i]) {
            out.push(b[i] as char); // the kernels are ASCII once their comments are gone
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && word(b[i]) {
            i += 1;
        }
        let id = &src[s..i];
        out.push_str(id);
        if !b[s].is_ascii_digit() && (s == 0 || b[s - 1] != b'.') && names.iter().any(|n| n == id) {
            out.push_str(suffix);
        }
    }
    out
}

/// One shader that computes `y_i = W_i x` for several matrices: the workgroups of the grid are divided between them, each part is the body of
/// that matrix's own kernel. The parameters (rows, columns, blocks) become constants. Bindings: x, then per matrix its weight buffers and y.
/// Returns the text and the number of workgroups.
pub(crate) fn fused_wgsl(parts: &[(&MvKernel, u64, u64)]) -> Result<(String, u64), String> {
    let wg = parts.first().ok_or("nothing to fuse")?.0.wg;
    let (mut head_all, mut body_all) = (String::new(), String::new());
    let (mut f16, mut sg) = (false, false);
    let mut binding = 1;
    let mut start = 0u64;
    for (i, (k, rows, cols)) in parts.iter().enumerate() {
        if k.wg != wg {
            return Err("the kernels have different workgroup sizes".into());
        }
        let src: String = k.wgsl.lines().map(|l| l.split("//").next().unwrap_or("").trim_end()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n") + "\n";
        if !src.is_ascii() {
            return Err("internal error: a kernel with text outside ASCII".into());
        }
        let at = once(&src, "@compute")?;
        let (head, main) = src.split_at(at);
        let open = main.find(") {\n").ok_or("internal error: a kernel without an entry point")? + 4;
        let close = main.rfind('}').ok_or("internal error: a kernel without an end")?;
        sg |= main[..open].contains("subgroup_id");
        let names: Vec<String> = module_names(head).into_iter().filter(|n| n != "x").collect();
        let mut decls = String::new();
        for l in head.lines() {
            if l.starts_with("enable f16") {
                f16 = true;
            } else if let Some(v) = l.strip_prefix("@group(0) @binding(").and_then(|r| r.split_once(") ")).map(|r| r.1) {
                let name = module_names(v).pop().unwrap_or_default();
                match name.as_str() {
                    "x" => {}
                    "p" => decls.push_str(&format!("const p: array<u32, 8> = array<u32, 8>({rows}u, {cols}u, 0u, {}u, 0u, 0u, 0u, 0u);\n", pack::blocks_per_row(k.dtype, *cols as usize))),
                    _ => {
                        decls.push_str(&format!("@group(0) @binding({binding}) {v}\n"));
                        binding += 1;
                    }
                }
            } else {
                decls.push_str(l);
                decls.push('\n');
            }
        }
        let group = "wid.y * nwg.x + wid.x";
        let body = &main[open..close];
        once(body, group)?;
        let body = body.replace(&format!("({group})"), "gi").replace(group, "gi");
        let suffix = format!("_m{i}");
        head_all.push_str(&rename(&decls, &names, &suffix));
        let n = rows.div_ceil(k.rows_per_group as u64);
        let first = if plant(3) { 0 } else { start };
        start += n;
        let open_branch = match (i, i + 1 == parts.len()) {
            (0, true) => "    {\n".to_string(),
            (0, false) => format!("    if (gw < {start}u) {{\n"),
            (_, false) => format!(" else if (gw < {start}u) {{\n"),
            _ => " else {\n".to_string(),
        };
        body_all.push_str(&format!("{open_branch}    let gi = gw - {first}u;\n{}    }}", rename(&body, &names, &suffix)));
    }
    let args = "@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, ";
    let text = format!(
        "{}@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;\n{head_all}\n@compute @workgroup_size({wg})\nfn main({args}{}\n    let gw = wid.y * nwg.x + wid.x;\n{body_all}\n}}\n",
        if f16 { "enable f16;\n" } else { "" },
        if sg { SG_ARGS } else { MAIN_ARGS }
    );
    Ok((text, start))
}

fn signature<'a>(parts: impl Iterator<Item = (&'a GpuMatrix, &'a MvKernel)>) -> String {
    parts.map(|(m, k)| format!("{}:{}x{}", k.key, m.rows, m.cols)).collect::<Vec<_>>().join("+")
}

impl FusedSet {
    /// Proves and times the combined dispatch of every distinct group in `sets` (one group per layer and use) with the kernels just chosen.
    /// Never fails: a group that cannot be combined, is wrong or is not faster keeps its separate dispatches.
    pub fn build(dev: &GpuDevice, sets: &[Vec<&GpuMatrix>], lanes_on: bool, kernels: &[MvEntry], lane_kernels: &[MvEntry]) -> FusedSet {
        let mut out = FusedSet::default();
        if switched_off("BURITI_NO_GPU_FAST") || switched_off("BURITI_NO_GPU_FUSED") || dev.report.software {
            return out;
        }
        let mut groups: Vec<(String, Vec<&Vec<&GpuMatrix>>)> = Vec::new();
        for s in sets.iter().filter(|s| s.len() > 1) {
            let Some(ks) = s.iter().map(|m| find(m, lanes_on, kernels, lane_kernels).map(|e| (*m, &e.1))).collect::<Option<Vec<_>>>() else { continue };
            let sig = signature(ks.into_iter());
            match groups.iter().position(|(g, _)| *g == sig) {
                Some(i) if groups[i].1.len() < 4 => groups[i].1.push(s),
                Some(_) => {}
                None => groups.push((sig, vec![s])),
            }
        }
        // a model whose layers differ has many groups: the first few are the common ones
        for (sig, same) in groups.into_iter().take(4) {
            let what = format!("one dispatch for {} x {}", same[0].len(), same[0].iter().map(|m| format!("{}x{}", m.rows, m.cols)).collect::<Vec<_>>().join("+"));
            let key = key_of(dev, &sig);
            let known = decided(&key);
            if let Some(e) = known.as_ref().filter(|e| e.choice != "fused") {
                add_entry(e);
                continue;
            }
            let made = Self::make(dev, &same, lanes_on, kernels, lane_kernels, known.is_none());
            let (e, item) = match (known, made) {
                (Some(e), Ok((pipe, groups, _))) => (e, Some((pipe, groups))),
                (_, Ok((pipe, groups, Some(t)))) => {
                    let cands = vec![Cand { name: "separate".into(), ms: t[0].map(|s| s * 1000.0), note: String::new() }, Cand { name: "fused".into(), ms: t[1].map(|s| s * 1000.0), note: String::new() }];
                    let win = pick(&cands);
                    let e = Entry { what, choice: cands[win].name.clone(), cands };
                    remember(&key, &e);
                    (e, (win == 1).then_some((pipe, groups)))
                }
                (_, Ok(_)) => continue,
                (_, Err(why)) => (Entry { what, cands: vec![Cand::new("separate"), Cand::refused("fused", why)], choice: "separate".into() }, None),
            };
            add_entry(&e);
            if let Some((pipe, groups)) = item {
                out.items.push(FusedItem { sig, pipe, groups });
            }
        }
        let _ = dev.check_health();
        out
    }

    /// Builds the combined pipeline of a group and, with `check`, compares it with the separate dispatches on the first set and times both on
    /// all of them. Returns the pipeline, its grid and the two times.
    #[allow(clippy::type_complexity)]
    pub(super) fn make(dev: &GpuDevice, same: &[&Vec<&GpuMatrix>], lanes_on: bool, kernels: &[MvEntry], lane_kernels: &[MvEntry], check: bool) -> Result<(Arc<wgpu::ComputePipeline>, [u32; 3], Option<Vec<Option<f64>>>), String> {
        let entries: Vec<&MvEntry> = same[0].iter().map(|m| find(m, lanes_on, kernels, lane_kernels)).collect::<Option<Vec<_>>>().ok_or("no kernel")?;
        if same.iter().any(|s| s.iter().any(|m| m.chunks.len() != 1)) {
            return Err("a matrix is split over several buffers".into());
        }
        let bound: usize = 1 + same[0].iter().map(|m| m.chunks[0].bufs.len() + 1).sum::<usize>();
        if bound > dev.caps.max_storage_buffers_per_shader_stage as usize {
            return Err(format!("needs {bound} buffers in one shader"));
        }
        let parts: Vec<(&MvKernel, u64, u64)> = entries.iter().zip(same[0]).map(|(e, m)| (&e.1, m.rows, m.cols)).collect();
        let (wgsl, total) = fused_wgsl(&parts)?;
        let groups = grid_2d(total, dev.caps.max_compute_workgroups_per_dimension)?;
        // same rule as the kernels: only when all of them run without the clear may the combined one
        let zero = entries.iter().any(|e| e.1.zero_init);
        let sig = signature(same[0].iter().copied().zip(entries.iter().map(|e| &e.1)));
        let pipe = dev.pipeline_opts(&format!("fused_{sig}"), &wgsl, "main", zero)?;
        if !check {
            return Ok((pipe, groups, None));
        }
        let x = dev.storage_from_f32(&pack::gen_x(same[0].iter().map(|m| m.cols).max().unwrap_or(4) as usize, 6), "fast.x")?;
        let ys = same[0].iter().map(|m| dev.create_storage(m.rows * 4, "fast.y")).collect::<Result<Vec<_>, String>>()?;
        let (mut apart, mut joined) = (Vec::new(), Vec::new());
        for s in same {
            for ((m, e), y) in s.iter().zip(&entries).zip(&ys) {
                apart.extend(matvec::steps(dev, e.1.rows_per_group, &e.2, &[*m], &x, y)?);
            }
            joined.push(fused_step(&pipe, groups, &s.iter().copied().zip(&ys).collect::<Vec<_>>(), &x));
        }
        // proof: the same numbers as the separate dispatches (which passed theirs), on the matrices of the first set
        dev.run_steps(&apart[..same[0].len()], 1, LIMIT)?;
        let want = same[0].iter().zip(&ys).map(|(m, y)| dev.read_back_f32(y, m.rows as usize, LIMIT)).collect::<Result<Vec<_>, String>>()?;
        for (m, y) in same[0].iter().zip(&ys) {
            dev.upload_f32(y, 0, &vec![POISON; m.rows as usize])?;
        }
        dev.run_steps(&joined[..1], 1, LIMIT)?;
        for ((m, y), w) in same[0].iter().zip(&ys).zip(&want) {
            let got = dev.read_back_f32(y, m.rows as usize, LIMIT)?;
            if !same_vector(&got, w) {
                return Err("wrong result here: not the numbers of the separate dispatches".into());
            }
        }
        let t = race(dev, &[apart, joined], ROUNDS, PASS_S, RACE_BUDGET);
        Ok((pipe, groups, Some(t)))
    }

    /// The combined dispatch of these matrices (with the kernels in use), when there is one. `outs` are their output buffers.
    pub fn step<'a>(&'a self, dev: &GpuDevice, parts: &[(&'a GpuMatrix, &MvKernel, &'a GpuBuffer)], x: &'a GpuBuffer) -> Option<Step<'a>> {
        if self.items.is_empty() || parts.iter().any(|(m, _, y)| m.chunks.len() != 1 || x.len < m.cols * 4 || y.len < m.rows * 4) {
            return None;
        }
        let sig = signature(parts.iter().map(|(m, k, _)| (*m, *k)));
        let it = self.items.iter().find(|i| i.sig == sig)?;
        if it.groups.iter().any(|&g| g > dev.caps.max_compute_workgroups_per_dimension) {
            return None;
        }
        Some(fused_step(&it.pipe, it.groups, &parts.iter().map(|(m, _, y)| (*m, *y)).collect::<Vec<_>>(), x))
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }
}

/// Equal up to the rounding of another instruction order: 1e-4 of the typical size of the output (`sum |w x|` is much larger than that, so this
/// is stricter than `pack::TOL`).
fn same_vector(got: &[f32], want: &[f32]) -> bool {
    let rms = (want.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / want.len().max(1) as f64).sqrt();
    got.len() == want.len() && rms.is_finite() && got.iter().zip(want).all(|(a, b)| (*a as f64 - *b as f64).abs() <= 1e-4 * rms)
}

fn fused_step<'a>(pipe: &'a wgpu::ComputePipeline, groups: [u32; 3], parts: &[(&'a GpuMatrix, &'a GpuBuffer)], x: &'a GpuBuffer) -> Step<'a> {
    let mut buffers = vec![x];
    for (m, y) in parts {
        buffers.extend(m.chunks[0].bufs.iter());
        buffers.push(*y);
    }
    Step { pipeline: pipe, buffers, groups }
}

// ------------------------------------------------------------------ the bench of the battery

/// What the child measures: K-quants first (what people download), then the others while the time lasts.
const BENCH_FORMATS: [Dtype; 10] = [Dtype::Q4K, Dtype::Q8_0, Dtype::Q6K, Dtype::F16, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q5K, Dtype::Q4_1, Dtype::Q5_1, Dtype::F32];
const BENCH_TIME: Duration = Duration::from_secs(90);

struct Bench {
    out: FastBench,
    start: Instant,
}

impl Bench {
    fn point(&mut self, kind: &str, d: Dtype, rows: u64, cols: u64, variant: &str) -> &mut FastPoint {
        let unit = if kind == "prefill" { "GFLOPS" } else { "GB/s" };
        self.out.points.push(FastPoint { kind: kind.into(), format: pack::name(d).into(), rows, cols, variant: variant.into(), unit: unit.into(), ..Default::default() });
        let n = self.out.points.len();
        &mut self.out.points[n - 1]
    }

    /// Proves and times `built` (name, error or reason) and appends a point for each; `work` = units of 1e9 per second of one pass.
    #[allow(clippy::too_many_arguments)]
    fn finish(&mut self, kind: &str, d: Dtype, rows: u64, cols: u64, names: &[String], errs: &[Result<f64, String>], times: &[Option<f64>], work: f64) {
        let mut t = times.iter();
        for (n, e) in names.iter().zip(errs) {
            let p = self.point(kind, d, rows, cols, n);
            match e {
                Err(why) => p.note = why.clone(),
                Ok(err) => {
                    p.err = if err.is_finite() { *err } else { 1e30 }; // JSON has no infinity
                    p.ok = *err <= pack::TOL;
                    match t.next().copied().flatten().filter(|s| s.is_finite() && *s > 0.0) {
                        Some(s) => p.value = work / s / 1e9,
                        None => p.ok = false,
                    }
                    if n.starts_with("f16x") {
                        p.note = "activations rounded to f16, never chosen".into();
                    } else if !p.ok {
                        p.note = if p.value > 0.0 { "wrong result on this adapter, never chosen".into() } else { "failed while it was timed".into() };
                    }
                }
            }
        }
    }

    fn prefill(&mut self, dev: &GpuDevice, d: Dtype, m: &GpuMatrix) -> Result<(), String> {
        const T: u32 = 64;
        let probe = GemmProbe::new(dev, d)?;
        let mut names: Vec<String> = vec!["plain".into()];
        names.extend(GEMM_VARIANTS.iter().map(|s| s.to_string()));
        names.extend(GEMM_VARIANTS[1..].iter().map(|s| format!("{s}_wide")));
        names.extend(COOP_VARIANTS.iter().map(|s| s.to_string()));
        if d == Dtype::F32 {
            names.truncate(2);
        }
        let (mut errs, mut built) = (Vec::new(), Vec::new());
        for n in &names {
            let r = gemm_allowed(&dev.caps, d, n).and_then(|_| gemm_kernel(d, n)).and_then(|k| {
                let p = k.pipeline(dev)?;
                let e = probe.error(dev, &k, &p)?;
                built.push((k, p));
                Ok(e)
            });
            errs.push(r);
        }
        let job = (m, gemm::gemm_params(dev, m)?);
        let x = dev.storage_from_f32(&pack::gen_x(T as usize * m.cols as usize, 5), "fast.x")?;
        let y = dev.create_storage(m.rows * T as u64 * 4, "fast.y")?;
        let tp = gemm::token_count_buffer(dev)?;
        gemm::set_tokens(dev, &tp, T)?;
        let rows = m.chunks[0].rows / 128 * 128;
        let seqs = built.iter().map(|(k, p)| Ok(vec![cut_steps(dev, k, p, &job, &x, &y, &tp, T, rows)?])).collect::<Result<Vec<_>, String>>()?;
        let times = race(dev, &seqs, 5, 0.02, Duration::from_secs(4));
        self.finish("prefill", d, m.rows, m.cols, &names, &errs, &times, 2.0 * rows as f64 * m.cols as f64 * T as f64);
        Ok(())
    }

    fn matvec(&mut self, dev: &GpuDevice, d: Dtype, mats: &[&GpuMatrix]) -> Result<(), String> {
        let m = mats[0];
        let probe = MvProbe::new(dev, d)?;
        let names: Vec<String> = mv_variants(d, m.cols <= matvec::LANES_MAX_COLS).iter().map(|s| s.to_string()).collect();
        let (mut errs, mut built) = (Vec::new(), Vec::new());
        for n in &names {
            let r = mv_allowed(&dev.caps, n).and_then(|_| mv_kernel(d, n)).and_then(|k| {
                let p = k.pipeline(dev)?;
                let e = probe.error(dev, &k, &p)?;
                built.push((k, p));
                Ok(e)
            });
            errs.push(r);
        }
        let (x, y) = matvec::make_io(dev, &pack::gen_x(m.cols as usize, 6), m.rows)?;
        let seqs = built.iter().map(|(k, p)| matvec::steps(dev, k.rows_per_group, p, mats, &x, &y)).collect::<Result<Vec<_>, String>>()?;
        let times = race(dev, &seqs, 5, 0.02, Duration::from_secs(4));
        self.finish("matvec", d, m.rows, m.cols, &names, &errs, &times, mats.iter().map(|m| m.resident_bytes as f64).sum());
        Ok(())
    }

    /// Q/K/V of a small and gate/up of a middle-sized layer, in one dispatch against separate ones, with the plain kernels.
    fn fused(&mut self, dev: &GpuDevice, d: Dtype, shapes: &[&[(u64, u64)]]) -> Result<(), String> {
        for shape in shapes {
            let mut sets = Vec::new();
            for copy in 0..3u64 {
                sets.push(shape.iter().map(|&(r, c)| upload_matrix(dev, d, r, c, &move |s, n| pack::gen_rows(d, s, n, c as usize, SEED + copy), None)).collect::<Result<Vec<_>, String>>()?);
            }
            let refs: Vec<Vec<&GpuMatrix>> = sets.iter().map(|s| s.iter().collect()).collect();
            let same: Vec<&Vec<&GpuMatrix>> = refs.iter().collect();
            let k = mv_kernel(d, "nz")?;
            let kernels = vec![(d, k.clone(), k.pipeline(dev)?)];
            let bytes: f64 = refs.iter().flatten().map(|m| m.resident_bytes as f64).sum();
            let (rows, cols) = (shape.iter().map(|s| s.0).sum::<u64>(), shape[0].1);
            let names = ["separate".to_string(), "fused".to_string()];
            match FusedSet::make(dev, &same, false, &kernels, &[], true) {
                Ok((_, _, Some(t))) => self.finish("fused", d, rows, cols, &names, &[Ok(0.0), Ok(0.0)], &t, bytes),
                Ok(_) => {}
                Err(why) => self.point("fused", d, rows, cols, "fused").note = why,
            }
        }
        Ok(())
    }

    fn format(&mut self, dev: &GpuDevice, d: Dtype) -> Result<(), String> {
        // a software adapter only shows that the kernels run
        let (rows, long, short) = if dev.report.software { (512u64, 2304u64, 512u64) } else { (4096, 4096, 1024) };
        for cols in [long, short] {
            let raw = pack::gen_rows(d, 0, rows, cols as usize, SEED);
            let rb = pack::native_row_bytes(d, cols as usize);
            let src = |s: u64, n: u64| raw[(s * rb) as usize..((s + n) * rb) as usize].to_vec();
            let one = pack::array_row_bytes(d, cols as usize).iter().sum::<u64>() * rows;
            let copies = if dev.report.software { 1 } else { (32u64 << 20).div_ceil(one).clamp(1, 8) };
            let mats = (0..copies).map(|_| upload_matrix(dev, d, rows, cols, &src, None)).collect::<Result<Vec<_>, String>>()?;
            if cols == long {
                self.prefill(dev, d, &mats[0])?;
            }
            self.matvec(dev, d, &mats.iter().collect::<Vec<_>>())?;
        }
        if matches!(d, Dtype::Q4K | Dtype::Q8_0) && !dev.report.software {
            self.fused(dev, d, &[&[(2048, 2048), (512, 2048), (512, 2048)], &[(6144, 2048), (6144, 2048)]])?;
        }
        Ok(())
    }
}

/// Measures every variant on the adapter `selector` names. For a throw-away process only.
pub(super) fn bench_here(selector: &str) -> FastBench {
    let dev = match GpuDevice::open(&AdapterSelector::parse(selector)) {
        Ok(d) => d,
        Err(e) => return FastBench { error: Some(e), ..Default::default() },
    };
    let mut b = Bench { out: FastBench { adapter: dev.name().to_string(), backend: dev.report.backend.clone(), features: features(&dev), ..Default::default() }, start: Instant::now() };
    let formats: &[Dtype] = if dev.report.software { &BENCH_FORMATS[..2] } else { &BENCH_FORMATS };
    for &d in formats {
        if b.start.elapsed() > BENCH_TIME {
            b.point("prefill", d, 0, 0, "all").note = "not measured: out of time".into();
            continue;
        }
        let r = b.format(&dev, d);
        dev.clear_pool();
        if let Err(e) = r {
            b.point("prefill", d, 0, 0, "all").note = e;
            // an error can be of one format; a device that no longer works ends the run
            if dev.is_lost() || dev.check_health().is_err() {
                b.out.error = Some("the device stopped answering; the remaining formats were not measured".into());
                break;
            }
        }
    }
    b.out.choices = super::best_of(&b.out.points);
    let out = b.out;
    std::mem::forget(dev); // dropping a device is what hangs in some drivers (D229); the process ends right after
    out
}
