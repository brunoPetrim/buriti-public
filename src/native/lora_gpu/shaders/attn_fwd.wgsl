// Causal self-attention forward with GQA, flash-free: one invocation per (query position, head), three passes over the keys (maximum, sum of
// exponentials, weighted sum of the values), so no per-thread array is needed. q, ctx: [t, nh*hd]; k, v: [t, nkv*hd] (q and k already rotated).
// mld[(ti*nh + h)*3 + {0,1}] = (maximum, sum of exponentials) kept for the backward. p = [t, nh, nkv, hd, scale as f32 bits].
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctx: array<f32>;
@group(0) @binding(4) var<storage, read_write> mld: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = p[0];
    let nh = p[1];
    let nkv = p[2];
    let hd = p[3];
    let scale = bitcast<f32>(p[4]);
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= t * nh) { return; }
    let ti = i / nh;
    let h = i % nh;
    let g = h / (nh / nkv);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let qb = ti * qd + h * hd;
    var mx = -3.0e38;
    for (var j = 0u; j <= ti; j = j + 1u) {
        let kb = j * kvd + g * hd;
        var sc0 = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) { sc0 = sc0 + q[qb + d] * k[kb + d]; }
        let sc = sc0 * scale;
        if (sc > mx) { mx = sc; }
    }
    var sum = 0.0;
    for (var j = 0u; j <= ti; j = j + 1u) {
        let kb = j * kvd + g * hd;
        var sc0 = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) { sc0 = sc0 + q[qb + d] * k[kb + d]; }
        sum = sum + exp(sc0 * scale - mx);
    }
    let inv = 1.0 / sum;
    for (var d = 0u; d < hd; d = d + 1u) { ctx[qb + d] = 0.0; }
    for (var j = 0u; j <= ti; j = j + 1u) {
        let kb = j * kvd + g * hd;
        var sc0 = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) { sc0 = sc0 + q[qb + d] * k[kb + d]; }
        let pj = exp(sc0 * scale - mx) * inv;
        for (var d = 0u; d < hd; d = d + 1u) { ctx[qb + d] = ctx[qb + d] + pj * v[kb + d]; }
    }
    mld[i * 3u] = mx;
    mld[i * 3u + 1u] = sum;
}
