// RMSNorm backward: dx[i] += r * dy[i] * w[i] - x[i] * c, c = r^3 * s / n, s = sum_j dy[j] * w[j] * x[j] (same lane-and-tree order as rms_fwd).
// One workgroup per row. p = [n, rows]. dx is ACCUMULATED into (zero it first for a plain product).
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> rstd: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read_write> dx: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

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
        acc = acc + dy[base + i] * w[i] * x[base + i];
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
    let r = rstd[row];
    let c = r * r * r * scratch[0] / f32(n);
    i = lid.x;
    loop {
        if (i >= n) { break; }
        dx[base + i] = dx[base + i] + (r * dy[base + i] * w[i] - x[base + i] * c);
        i = i + 256u;
    }
}
