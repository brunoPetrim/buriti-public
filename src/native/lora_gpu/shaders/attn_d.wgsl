// D[ti, h] = sum_d dctx[ti, h, d] * ctx[ti, h, d] (the "weighted sum of dp" term of the softmax backward), stored in mld[i*3 + 2].
// dctx and ctx are [t, nh*hd], so the row of (ti, h) starts at i*hd with i = ti*nh + h. p = [t*nh, hd].
@group(0) @binding(0) var<storage, read> dctx: array<f32>;
@group(0) @binding(1) var<storage, read> ctx: array<f32>;
@group(0) @binding(2) var<storage, read_write> mld: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p[0]) { return; }
    let hd = p[1];
    var s = 0.0;
    for (var d = 0u; d < hd; d = d + 1u) { s = s + dctx[i * hd + d] * ctx[i * hd + d]; }
    mld[i * 3u + 2u] = s;
}
