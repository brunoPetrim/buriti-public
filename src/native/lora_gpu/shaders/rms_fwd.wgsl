// RMSNorm forward with the reciprocal deviation kept for the backward. One workgroup per row of n values; the same weight w serves every row.
// y[r][i] = x[r][i] * inv_r * w[i], inv_r = 1 / sqrt(mean(x[r]^2) + eps), rstd[r] = inv_r. p = [n, rows, eps as f32 bits].
// The sum of squares: 256 lanes each add the elements lane, lane + 256, ... in order, then a halving tree (the order of `mirror::row_sumsq`).
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read_write> rstd: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32>;

var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let n = p[0];
    let row = wid.y * nwg.x + wid.x;
    if (row >= p[1]) { return; }
    let base = row * n;
    var acc = 0.0;
    var i = lid.x;
    loop {
        if (i >= n) { break; }
        let v = x[base + i];
        acc = acc + v * v;
        i = i + 256u;
    }
    scratch[lid.x] = acc;
    workgroupBarrier();
    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (lid.x < s) {
            scratch[lid.x] = scratch[lid.x] + scratch[lid.x + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }
    let ss = scratch[0] / f32(n);
    let inv = 1.0 / sqrt(ss + bitcast<f32>(p[2]));
    if (lid.x == 0u) { rstd[row] = inv; }
    i = lid.x;
    loop {
        if (i >= n) { break; }
        y[base + i] = x[base + i] * inv * w[i];
        i = i + 256u;
    }
}
